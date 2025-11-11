# To reproduce

```
conda create -n hls4ml-exp python=3.11
conda activate hls4ml-exp

git clone git@github.com:fastmachinelearning/hls4ml.git
cd hls4ml
git checkout v1.2.0
pip install -e .[qkeras,profiling]
```

To run:
```
cd exp
python exp.py
```

Tmux commands:
```
tmux new -s myjob        # opens a new tmux session

# detach:  Ctrl-b  then  d

tmux ls
tmux attach -t myjob
```
