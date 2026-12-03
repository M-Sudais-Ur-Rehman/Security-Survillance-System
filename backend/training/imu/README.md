# Wearable activity + fall model

`train_har.py` trains `HarTCN` (residual dilated temporal CNN, ~150k parameters) on 2.56 s windows
of 50 Hz accelerometer + gyroscope data and exports `models/har/har_tcn.onnx`, which the server
loads automatically (`GET /api/sensors/models` shows which backend is active).

## 1. Get the data

Download any subset into one folder (licences differ, so they are not redistributed here):

| Dataset | Folder to unpack | Contents |
|---------|------------------|----------|
| [UCI-HAR](https://archive.ics.uci.edu/dataset/240) | `UCI HAR Dataset/` | 30 people, waist phone, 6 activities |
| [WISDM v1.1](https://www.cis.fordham.edu/wisdm/dataset.php) | `WISDM_ar_v1.1/` | 36 people, pocket phone, acc only |
| [KU-HAR](https://data.mendeley.com/datasets/45f952y38r) | `KU-HAR/1.Raw_time_domian_data/` | 90 people, 18 activities incl. jumping |
| [SisFall](http://sistemic.udea.edu.co/en/research/projects/english-falls/) | `SisFall_dataset/` | 38 people, 15 fall types + ADLs |
| [MobiAct v2](https://bmi.hmu.gr/the-mobifall-and-mobiact-datasets-2/) | `MobiAct_Dataset_v2.0/` | 66 people, falls + ADLs, pocket phone |
| our recordings | `imu_dataset/` (copy or point at `backend/data`) | phone page recordings + alert feedback |

Labels are mapped onto `standing, sitting, lying, walking, running, upstairs, downstairs, jumping, fall`
(see `datasets.py`). Fall windows are centred on the impact.

## 2. Train

```bash
cd backend
pip install -r requirements-train.txt          # see the file for AMD / NVIDIA variants
python -m training.imu.train_har --data D:/datasets/har
python -m training.imu.train_har --data D:/datasets/har --datasets uci,sisfall,local --epochs 60
python -m training.imu.train_har --synthetic --epochs 3   # 1-minute smoke test with generated data
```

Hardware: `--device auto` picks CUDA / ROCm, then DirectML (`pip install torch-directml` on Windows
for the RX 6600), then CPU. The model is small: 40 epochs on all five datasets take roughly
10 to 20 minutes on a CPU and a few minutes on a GPU.

The test split holds out 20 % of the **subjects** of each dataset, so the metrics in
`models/har/report.md` are for people the model has never seen. Check `fall_sensitivity` and
the confusion matrix before deploying.

## 3. Deploy

The server reads `models/har/har_tcn.onnx` + `har_tcn.json` on start. To swap models live:
`POST /api/sensors/models/reload` (admin). For inference hardware set `ML_DEVICE` (the HAR model
itself always runs on CPU, which is faster for windows this small).

## 4. Improve with your own data

Fine-tune on recordings from your actual wearers and mounting position:

```bash
python -m training.imu.train_har --data backend/data --datasets local,uci,sisfall --finetune models/har/har_tcn.pt --epochs 15
```
