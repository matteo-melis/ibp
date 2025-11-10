Baseline implementation of IBP (arXiv:1810.12715) in PyTorch.

To run, create a venv with `python==3.12` and run `pip install -r requirements.txt` in the home directory.

If you want to train, for example, the "small" cnn model from Gowal et. al 2018's paper you can simply run:

`python -m cli.train_script --save_name "mnist_small_cnn"` inside the home directory. The evaluation script can be run in a similar fashion. 

For full details please refer to the source code inside the cli folder or run `python -m cli.[train,eval]_script --help`.

