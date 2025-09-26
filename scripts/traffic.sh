
model_name=DPTF

root_path_name=./dataset/
data_path_name=traffic.csv
model_id_name=traffic
data_name=custom

seq_len=864


for pred_len in 96 192 336 720
do
  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --period_len 4 24 72 144 \
    --downsample_len 2 4 \
    --trend_activation 'gelu' \
    --dropout 0 \
    --enc_in 862 \
    --c_out 862 \
    --train_epochs 30 \
    --patience 5 \
    --itr 1 \
    --batch_size 64 \
    --learning_rate 0.005
done