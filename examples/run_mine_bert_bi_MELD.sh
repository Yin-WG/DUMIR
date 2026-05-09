#!/usr/bin bash

for dataset in 'MELD'
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'mine' \
        --method 'mine' \
        --train \
        --data_mode 'binary-class' \
        --save_results \
        --seed $seed \
        --gpu_id '0' \
        --video_feats_path 'video_feats.pkl' \
        --audio_feats_path 'audio_feats.pkl' \
        --text_backbone 'bert-large-uncased' \
        --config_file_name 'mine_bert_bi_meld' \
        --results_file_name 'mine_bert_bi_meld.csv'
    done
done