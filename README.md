## Getting Started

### Environment Requirements

To get started, ensure you have Conda installed on your system and follow these steps to set up the environment:

```
conda create -n DPTF python=3.8
conda activate DPTF
pip install -r requirements.txt
```

### Training Example
You can specify separate scripts to run independent tasks, such as obtaining results on etth1 and others:

```
sh scripts/ETTh1.sh
```
