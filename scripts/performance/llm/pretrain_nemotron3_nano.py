# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
import argparse
from os.path import basename, splitext

import fiddle as fdl
import fiddle._src.experimental.dataclasses as fdl_dc
import nemo_run as run
from nemo import lightning as nl

# CHANGE: Import the Nemotron 3 Nano recipe instead of Nemotron-4
from nemo.collections.llm.recipes.nemotron3_nano import pretrain_recipe
from nemo.collections.llm.recipes.tp_overlap_configs.userbuffers import userbuffers_bf16_b200_h6144_tp2_mbs1_seqlen4096
from nemo.collections.nlp.modules.common.tokenizer_utils import get_nmt_tokenizer
from nemo.lightning.run.plugins import MemoryProfilePlugin, NsysPlugin

from ..argument_parser import parse_additional_slurm_params, parse_cli_args
from ..executors import runai_executor, slurm_executor
from ..helpers import (
    args_sanity_check,
    build_perf_env_plugin,
    build_torch_profiler_plugin,
    get_user_configs,
    logging,
    set_exp_logging_configs,
    set_primary_perf_configs,
)
from ..utils import get_comm_overlap_callback_idx, hf_tokenizer

def override_recipe_configs(
    args, num_nodes, mbs, gbs, tp_size, pp_size, cp_size, vp_size, ep_size,
    num_layers, hidden_size, enable_cuda_graphs,
):
    # Use the Hybrid MoE recipe
    recipe = pretrain_recipe(performance_mode=True)
    
    recipe = set_primary_perf_configs(
        recipe, "pre_train", num_nodes, args.gpus_per_node, mbs, gbs,
        args.max_steps, tp_size, pp_size, cp_size, vp_size, ep_size,
        enable_cuda_graphs=enable_cuda_graphs,
        use_mcore_fsdp=args.use_mcore_fsdp,
        use_fsdp_double_buffer=args.use_fsdp_double_buffer,
        use_user_buffer_registration=args.use_user_buffer_registration,
        use_sharp=args.use_sharp,
        compute_dtype=args.compute_dtype,
        fp8_recipe=args.fp8_recipe,
        nccl_communicator_config_path=args.nccl_communicator_config_path,
    )
    
    # Handle checkpoint save/load
    if hasattr(args, 'checkpoint_save') and args.checkpoint_save:
        from nemo.lightning.pytorch.callbacks import ModelCheckpoint
        checkpoint_callback = run.Config(
            ModelCheckpoint,
            save_last=True,
            monitor="reduced_train_loss",
            save_top_k=1,
            save_on_train_epoch_end=True,
        )
        if recipe.trainer.callbacks is None:
            recipe.trainer.callbacks = []
        recipe.trainer.callbacks.append(checkpoint_callback)
    
    if hasattr(args, 'checkpoint_load_path') and args.checkpoint_load_path:
        recipe.resume.restore_config = run.Config(
            nl.RestoreConfig,
            path=args.checkpoint_load_path,
        )
    
    # Update logging family to nemotron3
    recipe = set_exp_logging_configs(
        recipe, "pre_train", "llm", "nemotron3", args.tensorboard, args.wandb, args.wandb_prj_name, args.wandb_job_name
    )

    # Nemotron 3 Nano specific tokenizer (v3 uses 256k vocab)
    if args.hf_token:
        recipe.data.tokenizer = hf_tokenizer("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B")
    else:
        recipe.data.tokenizer = run.Config(
            get_nmt_tokenizer, library="null", model_name="NullTokenizer", vocab_size=256000
        )
    recipe.model.tokenizer = recipe.data.tokenizer

    # Optimization for Blackwell/Hybrid MoE
    gpu_type = args.gpu.lower()
    comm_overlap_callback_idx = get_comm_overlap_callback_idx(recipe.trainer.callbacks)
    
    if gpu_type in ["b200", "gb200"]:
        # Specific userbuffer overlap config for Nemotron 3 Nano 30B
        tp_comm_overlap_cfg = userbuffers_bf16_b200_h6144_tp2_mbs1_seqlen4096
        tp_comm_overlap_cfg = fdl.cast(run.Config, fdl_dc.convert_dataclasses_to_configs(tp_comm_overlap_cfg))
        if comm_overlap_callback_idx is not None:
            recipe.trainer.callbacks[comm_overlap_callback_idx].tp_comm_overlap_cfg = tp_comm_overlap_cfg

    return recipe

if __name__ == "__main__":
    args = parse_cli_args().parse_args()
    args_sanity_check(args)

    additional_slurm_params = None
    if hasattr(args, 'additional_slurm_params') and args.additional_slurm_params:
        additional_slurm_params = parse_additional_slurm_params(args.additional_slurm_params)

    # CHANGE: Reference 'nemotron3' and 'nano' in user configs
    kwargs = get_user_configs(args.gpu.lower(), "pre_train", "nemotron3", "nano", args)
    (num_nodes, mbs, gbs, tp_size, pp_size, cp_size, vp_size, ep_size, num_layers, hidden_size, _, enable_cuda_graphs) = kwargs[:12]

    recipe = override_recipe_configs(
        args, num_nodes, mbs, gbs, tp_size, pp_size, cp_size, vp_size, ep_size,
        num_layers, hidden_size, enable_cuda_graphs
    )

    exp_config = f"gpus{args.num_gpus}_tp{tp_size}_ep{ep_size}_pp{pp_size}_{mbs}mbs"
    exp_name = f"{splitext(basename(__file__))[0]}_{args.compute_dtype}_{exp_config}"

    env_vars = {}
    if args.gpu.lower() == 'gb200':
        env_vars |= {"NCCL_NET_GDR_LEVEL": "PHB"}

    if args.cluster_type == "local":
        # Local execution - no upload, runs directly on this machine
        executor = run.LocalExecutor()
    elif args.cluster_type == "runai":
        pvcs = []
        for item in args.custom_mounts:
            parts = item.split(':')
            if len(parts) != 3:
                raise argparse.ArgumentTypeError("Each mount must be in name:path:claimName format")
            pvcs.append(
                {
                    "name": parts[0],
                    "path": parts[1],
                    "existingPvc": True,
                    "claimName": parts[2],
                }
            )
        executor = runai_executor(
            base_url=args.base_url,
            app_id=args.app_id,
            app_secret=args.app_secret,
            project_name=args.project_name,
            nodes=num_nodes,
            num_gpus_per_node=args.gpus_per_node,
            container_image=args.container_image,
            pvc_nemo_run_dir=args.pvc_nemo_run_dir,
            custom_mounts=pvcs,
            custom_env_vars=env_vars,
            hf_token=args.hf_token,
            wandb_key=args.wandb_key,
        )
    else:
        executor = slurm_executor(
            args.gpu.lower(),
            args.account,
            args.partition,
            args.log_dir,
            num_nodes,
            args.gpus_per_node,
            args.time_limit,
            args.container_image,
            custom_mounts=args.custom_mounts,
            custom_env_vars=env_vars,
            hf_token=args.hf_token,
            nemo_home=args.nemo_home,
            wandb_key=args.wandb_key,
            network='sharp' if args.use_sharp else None,
            additional_slurm_params=additional_slurm_params,
        )

    plugins = [build_perf_env_plugin(args, pp_size=pp_size)]

    if args.enable_nsys:
        plugins.append(
            NsysPlugin(
                start_step=args.profiling_start_step,
                end_step=args.profiling_stop_step,
                ranks=list(range(num_nodes * args.gpus_per_node)),
                nsys_gpu_metrics=args.profiling_gpu_metrics,
            )
        )

    if torch_profiler_plugin := build_torch_profiler_plugin(args):
        plugins.append(torch_profiler_plugin)

    if args.enable_memory_profile:
        plugins.append(MemoryProfilePlugin(dir=args.memory_profile_out_path))

    with run.Experiment(exp_name) as exp:
        exp.add(
            recipe,
            executor=executor,
            name=exp_name,
            plugins=plugins,
        )

        if not args.dryrun:
            exp.run(sequential=True, detach=True)
        else:
            exp.dryrun()