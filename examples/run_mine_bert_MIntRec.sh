#!/usr/bin bash

for dataset in 'MIntRec'
do
    for seed in 0 1 2 3
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'mine' \
        --method 'mine' \
        --data_mode 'multi-class' \
        --train \
        --save_results \
        --seed $seed \
        --gpu_id '4' \
        --video_feats_path 'video_feats.pkl' \
        --audio_feats_path 'audio_feats.pkl' \
        --text_backbone 'bert-large-uncased' \
        --config_file_name 'mine_bert_MIntRec' \
        --results_file_name 'mine_bert_MIntRec_Mar.csv'
    done
done
