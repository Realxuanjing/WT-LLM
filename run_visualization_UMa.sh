#!/bin/bash

# Define parameters
velocities=(0 10 25 50 60)
snrs=(0 5 10 15)

# Define explicitly specified output directories
declare -A output_dirs
# NMSE output directories
# output_dirs["nmse_velocity"]="Figures/page_12/uma/nmse_vs_velocity"
# output_dirs["nmse_snr"]="Figures/page_12/uma/nmse_vs_snr"
# output_dirs["nmse_dataframe"]="Figures/page_12/uma/nmse_vs_dataframe"

# output_dirs["nmse_velocity"]="Figures/page_6/test/nmse_vs_velocity"
# output_dirs["nmse_snr"]="Figures/page_6/test/nmse_vs_snr"
# output_dirs["nmse_dataframe"]="Figures/page_6/test/nmse_vs_dataframe"

# output_dirs["nmse_velocity"]="Figures/page_6/uma/nmse_vs_velocity"
# output_dirs["nmse_snr"]="Figures/page_6/uma/nmse_vs_snr"
# output_dirs["nmse_dataframe"]="Figures/page_6/uma/nmse_vs_dataframe"

output_dirs["nmse_velocity"]="Figures/page_6/abla/nmse_vs_velocity"
output_dirs["nmse_snr"]="Figures/page_6/abla/nmse_vs_snr"
output_dirs["nmse_dataframe"]="Figures/page_6/abla/nmse_vs_dataframe"

# Common parameters
# labels=( "RNN" "LSTM" "GRU" "Transformer" "LLM4CP" "SCA-LLM" "Ours(WT-LLM)" ) 
# labels=(  "test" "Ours(WT-LLM)" ) 
labels=( "Flatten real and imaginary parts" "Without Discrete Wavelet Enhancement" "Without LLM backbone" "Without pre-trained parameters loaded" "Ours(Full)") 
results=(
    # "page_6_results/baseline/UMa/RNN_sl24_pl6_20250407_055018_eval_20250407_091338.json" 
    # "page_6_results/baseline/UMa/LSTM_sl24_pl6_20250407_050726_eval_20250407_084228.json"
    # "page_6_results/baseline/UMa/GRU_sl24_pl6_20250407_054721_eval_20250407_092153.json"
    # "page_6_results/baseline/UMa/Informer_sl24_pl6_20250407_124130_eval_20250407_141119.json"
    # "page_6_results/baseline/UMa/GPT4CP_sl24_pl6_20250407_170951_eval_20250407_205038.json"
    # "page_6_results/baseline/UMa/SPAGPT2_sl24_pl6_20250407_092052_eval_20250407_114319.json"


    "Results/test/WTLLM_no_stem_sl24_pl6_20260414_194646_eval_20260415_003111.json"  # no_stem
    "Results/test/WTLLM_no_mixer_sl24_pl6_20260414_194607_eval_20260415_003108.json"  # no_attention
    "Results/test/WTLLM_no_gpt_sl24_pl6_20260414_194501_eval_20260415_002503.json"  # no_gpt
    "page_6_results/abla/wt_noPreTrainedGPT_sl24_pl6_20260410_002203_eval_20260410_110715.json"  # no_pretrained
    
    "page_6_results/ours/uma/WTLLM_original_sl24_pl6_20260413_145147_eval_20260413_181818.json"  # original删除没用的模块,level1
)

# 1. NMSE vs Velocity (fixing SNR)
echo "Running visualization for NMSE vs velocity"
for s in "${snrs[@]}"; do
    output_dir="${output_dirs["nmse_velocity"]}/snr${s}"
    mkdir -p "$output_dir"
    
    python result_visualization.py \
        --labels "${labels[@]}" \
        --results "${results[@]}" \
        --metric "nmse" \
        --output_dir "$output_dir" \
        --plot_type "velocity" \
        --snr "$s"
done

# 2. NMSE vs SNR (fixing velocity)
echo "Running visualization for NMSE vs SNR"
for v in "${velocities[@]}"; do
    output_dir="${output_dirs["nmse_snr"]}/v${v}"
    mkdir -p "$output_dir"
    
    python result_visualization.py \
        --labels "${labels[@]}" \
        --results "${results[@]}" \
        --metric "nmse" \
        --output_dir "$output_dir" \
        --plot_type "snr" \
        --velocity "$v"
done

# 3. NMSE vs Dataframe (for each velocity and SNR combination)
echo "Running visualization for NMSE vs dataframe"
for v in "${velocities[@]}"; do
    for s in "${snrs[@]}"; do
        output_dir="${output_dirs["nmse_dataframe"]}/v${v}_snr${s}"
        mkdir -p "$output_dir"
        
        python result_visualization.py \
            --labels "${labels[@]}" \
            --results "${results[@]}" \
            --metric "nmse" \
            --output_dir "$output_dir" \
            --velocity "$v" \
            --snr "$s" \
            --plot_type "step"
    done
done

echo "All visualizations completed!" 