#!/usr/bin bash

for dataset in 'MELD'
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'nmfir' \
        --method 'nmfir' \
        --data_mode 'multi-class' \
        --train \
        --save_results \
        --seed $seed \
        --gpu_id '4' \
        --video_feats_path 'video_feats.pkl' \
        --audio_feats_path 'audio_feats.pkl' \
        --text_backbone 'bert-large-uncased' \
        --config_file_name 'nmfir_bert_MELD' \
        --results_file_name 'nmfir_bert_MELD.csv'
    done
done