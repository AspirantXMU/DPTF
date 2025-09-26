model_name=DPTF

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=ECL
data_name=custom

seq_len=1680


for pred_len in 96 192 336 720
do
  python -u run_longExp.py \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id ${model_id_name}_${seq_len}_${pred_len} \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --period_len 4 24 48 168 \
    --downsample_len 2 4 \
    --enc_in 321 \
    --c_out 321 \
    --train_epochs 30 \
    --patience 5 \
    --itr 1 \
    --batch_size 256 \
    --learning_rate 0.005
done