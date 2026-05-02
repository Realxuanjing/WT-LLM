import argparse
import importlib
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from csi_dataset_4d import FlexibleCSIDataset4D, km_h_to_velocity_idx
from utils.evaluation_metrics import calculate_nmse_per_step, calculate_spectral_efficiency_per_step
from utils.model_io import load_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified fair evaluation for mixed checkpoints (baseline 3D + new 4D models)"
    )
    parser.add_argument(
        "--model_specs",
        type=str,
        required=True,
        help=(
            "Semicolon-separated model specs in format "
            "name|model_class|ckpt_path;name2|model_class|ckpt_path"
        ),
    )
    parser.add_argument(
        "--data_file_path",
        type=str,
        default="channel_data/2.4GHz/UMa_NLOS/2.4GHz_UMa_Test.mat",
        help="Path to full CSI test file",
    )
    parser.add_argument("--seq_len", type=int, default=24)
    parser.add_argument("--pred_len", type=int, default=6)
    parser.add_argument(
        "--test_velocities",
        type=str,
        default="0,5,10,15,20,25,30,35,40,45,50,55,60",
    )
    parser.add_argument(
        "--test_snrs",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="output/fair_results")
    return parser.parse_args()


def parse_model_specs(specs_str: str) -> List[Dict[str, str]]:
    specs: List[Dict[str, str]] = []
    for item in specs_str.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split("|")]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid model spec: '{item}'. Expected format name|model_class|ckpt_path"
            )
        specs.append({
            'name': parts[0],
            'model_class': parts[1],
            'ckpt_path': parts[2],
        })
    if not specs:
        raise ValueError("No valid model specs were provided.")
    return specs


def load_model_by_spec(model_spec: Dict[str, str], device: torch.device):
    module_path, class_name = model_spec['model_class'].rsplit('.', 1)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)
    model = load_model(model_class, model_spec['ckpt_path'], map_location=device)
    model.eval()
    return model


def infer_model_mode(model: torch.nn.Module, sample_history: torch.Tensor) -> str:
    """
    Detect whether model expects:
      - 4d input: (B, L, K, N) and outputs (B, P, K, N)
      - 3d input: (B, L, N) and outputs (B, P, N)
    """
    with torch.no_grad():
        try:
            y = model(sample_history)
            if y.ndim == 4:
                return '4d'
        except Exception:
            pass

        try:
            y = model(sample_history[:, :, 0, :])
            if y.ndim == 3:
                return '3d'
        except Exception as e:
            raise RuntimeError(f"Cannot infer model input mode automatically: {e}")

    raise RuntimeError("Failed to infer model mode: output shape is unsupported.")


def predict_full_csi(model: torch.nn.Module, hist: torch.Tensor, mode: str) -> torch.Tensor:
    """
    hist: (B, L, K, N)
    returns pred: (B, P, K, N)
    """
    if mode == '4d':
        pred = model(hist)
        if pred.ndim != 4:
            raise ValueError(f"4d model output must be 4D, got shape {pred.shape}")
        return pred

    if mode == '3d':
        _, _, K, _ = hist.shape
        pred_list = []
        for k in range(K):
            pred_k = model(hist[:, :, k, :])
            if pred_k.ndim != 3:
                raise ValueError(f"3d model output must be 3D, got shape {pred_k.shape}")
            pred_list.append(pred_k)
        return torch.stack(pred_list, dim=2)

    raise ValueError(f"Unknown model mode: {mode}")


def evaluate_one_model_fair(
    model: torch.nn.Module,
    model_mode: str,
    dataset: FlexibleCSIDataset4D,
    velocities: List[int],
    snr_values: List[float],
    batch_size: int,
) -> Dict:
    device = next(model.parameters()).device

    results = {
        'nmse': {'per_step': {}, 'avg': {}},
        'se': {
            'est': {'per_step': {}, 'avg': {}},
            'true': {'per_step': {}, 'avg': {}},
        },
    }

    original_active_velocities = dataset.active_velocity_indices.copy()
    original_snr = dataset.current_snr

    for v in velocities:
        v_idx = km_h_to_velocity_idx(v)
        dataset.set_active_velocities([v_idx])

        for snr_db in snr_values:
            dataset.set_snr(snr_db)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

            all_preds = []
            all_targets = []

            with torch.no_grad():
                for batch in loader:
                    hist = batch['history'].to(device)
                    fut = batch['future'].to(device)
                    pred = predict_full_csi(model, hist, model_mode)
                    all_preds.append(pred)
                    all_targets.append(fut)

            if len(all_preds) == 0:
                continue

            preds = torch.cat(all_preds, dim=0)
            targets = torch.cat(all_targets, dim=0)

            B, P, K, F = preds.shape
            preds_flat = preds.reshape(B, P, K * F)
            targets_flat = targets.reshape(B, P, K * F)

            nmse_per_step = calculate_nmse_per_step(preds_flat, targets_flat)
            nmse_avg = torch.mean(nmse_per_step)

            se_est_steps = []
            se_true_steps = []
            for k in range(K):
                est_k = preds[:, :, k, :]
                true_k = targets[:, :, k, :]
                se_est_k, se_true_k = calculate_spectral_efficiency_per_step(
                    est_k,
                    true_k,
                    dataset.Nr,
                    dataset.Nt,
                    snr_db,
                    device,
                )
                se_est_steps.append(se_est_k)
                se_true_steps.append(se_true_k)

            se_est_per_step = torch.stack(se_est_steps, dim=0).mean(dim=0)
            se_true_per_step = torch.stack(se_true_steps, dim=0).mean(dim=0)

            key = (v, snr_db)
            results['nmse']['per_step'][key] = nmse_per_step.detach().cpu().tolist()
            results['nmse']['avg'][key] = float(nmse_avg.detach().cpu().item())
            results['se']['est']['per_step'][key] = se_est_per_step.detach().cpu().tolist()
            results['se']['est']['avg'][key] = float(se_est_per_step.mean().detach().cpu().item())
            results['se']['true']['per_step'][key] = se_true_per_step.detach().cpu().tolist()
            results['se']['true']['avg'][key] = float(se_true_per_step.mean().detach().cpu().item())

    dataset.set_active_velocities(original_active_velocities)
    if original_snr is not None:
        dataset.set_snr(original_snr)

    return results


def aggregate_global_metrics(model_results: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    summary = {}
    for name, res in model_results.items():
        nmse_values = list(res['nmse']['avg'].values())
        se_values = list(res['se']['est']['avg'].values())

        summary[name] = {
            'global_avg_nmse': float(np.mean(nmse_values)) if nmse_values else float('nan'),
            'global_avg_est_se': float(np.mean(se_values)) if se_values else float('nan'),
        }
    return summary


def save_fair_results(
    model_results: Dict[str, Dict],
    summary: Dict[str, Dict[str, float]],
    args,
    model_specs: List[Dict[str, str]],
):
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    out_json = os.path.join(args.output_dir, f"fair_compare_{timestamp}.json")
    out_pkl = os.path.join(args.output_dir, f"fair_compare_{timestamp}.pkl")

    json_obj = {
        'timestamp': timestamp,
        'settings': {
            'data_file_path': args.data_file_path,
            'seq_len': args.seq_len,
            'pred_len': args.pred_len,
            'test_velocities': [int(v) for v in args.test_velocities.split(',')],
            'test_snrs': [float(s) for s in args.test_snrs.split(',')],
            'batch_size': args.batch_size,
            'device': args.device,
        },
        'models': model_specs,
        'summary': summary,
        'results': {},
    }

    for model_name, res in model_results.items():
        item = {
            'nmse': {'average': {}, 'per_step': {}},
            'se': {
                'estimated': {'average': {}, 'per_step': {}},
                'true': {'average': {}, 'per_step': {}},
            },
        }

        for (v, s), value in res['nmse']['avg'].items():
            item['nmse']['average'][f"{v}km/h_{s}dB"] = value
        for (v, s), values in res['nmse']['per_step'].items():
            item['nmse']['per_step'][f"{v}km/h_{s}dB"] = [float(x) for x in values]

        for (v, s), value in res['se']['est']['avg'].items():
            item['se']['estimated']['average'][f"{v}km/h_{s}dB"] = value
        for (v, s), values in res['se']['est']['per_step'].items():
            item['se']['estimated']['per_step'][f"{v}km/h_{s}dB"] = [float(x) for x in values]

        for (v, s), value in res['se']['true']['avg'].items():
            item['se']['true']['average'][f"{v}km/h_{s}dB"] = value
        for (v, s), values in res['se']['true']['per_step'].items():
            item['se']['true']['per_step'][f"{v}km/h_{s}dB"] = [float(x) for x in values]

        json_obj['results'][model_name] = item

    with open(out_json, 'w') as f:
        json.dump(json_obj, f, indent=2)

    torch.save(
        {
            'timestamp': timestamp,
            'args': vars(args),
            'model_specs': model_specs,
            'summary': summary,
            'model_results': model_results,
        },
        out_pkl,
    )

    print(f"Fair comparison results saved to:")
    print(f"  JSON: {out_json}")
    print(f"  PKL : {out_pkl}")


def main():
    args = parse_args()

    if args.device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model_specs = parse_model_specs(args.model_specs)
    velocities = [int(v) for v in args.test_velocities.split(',')]
    snrs = [float(s) for s in args.test_snrs.split(',')]

    dataset = FlexibleCSIDataset4D(
        file_path=args.data_file_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        is_training=False,
        snr_db=10.0,
        verbose=True,
    )

    probe_loader = DataLoader(dataset, batch_size=min(2, args.batch_size), shuffle=False)
    probe_batch = next(iter(probe_loader))
    probe_history = probe_batch['history'].to(device)

    all_results: Dict[str, Dict] = {}
    reference_true_se = None

    for spec in model_specs:
        print(f"\n=== Evaluating {spec['name']} ===")
        print(f"Class: {spec['model_class']}")
        print(f"Ckpt : {spec['ckpt_path']}")

        model = load_model_by_spec(spec, device)
        mode = infer_model_mode(model, probe_history)
        print(f"Detected model mode: {mode}")

        model_res = evaluate_one_model_fair(
            model=model,
            model_mode=mode,
            dataset=dataset,
            velocities=velocities,
            snr_values=snrs,
            batch_size=args.batch_size,
        )

        if reference_true_se is None:
            reference_true_se = model_res['se']['true']
        else:
            model_res['se']['true'] = reference_true_se

        all_results[spec['name']] = model_res

    summary = aggregate_global_metrics(all_results)
    print("\n=== Global Summary (fair unified test) ===")
    for model_name, vals in summary.items():
        print(
            f"{model_name}: "
            f"global_avg_nmse={vals['global_avg_nmse']:.6f}, "
            f"global_avg_est_se={vals['global_avg_est_se']:.6f}"
        )

    save_fair_results(all_results, summary, args, model_specs)


if __name__ == "__main__":
    main()
