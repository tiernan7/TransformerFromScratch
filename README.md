# Transformer from scratch

A transformer implemented in Python using only NumPy, with RNA property prediction as the intended application. The current implementation produces a representation for each token using bidirectional self-attention and learned positional embeddings.

## Environment

- Python **3.14.10**, recorded in `.python-version` for pyenv.
- NumPy **2.5.5**, pinned in `requirements.txt`.
- pytest **9.2.0**, used to run the tests.

Python's built-in `venv` creates an isolated environment for this project's packages. The virtual environment uses the interpreter that creates it; Python itself is not a package in `requirements.txt`.

Your current setup already has Python 3.14.10 available as `python3`, so you can create and use the environment without installing pyenv. The `.python-version` file only selects an interpreter when pyenv is installed and initialized; it does not enforce the version by itself.

## Create the project environment

Run these commands from the project directory, `TransformerFromScratch`, with any other virtual environment deactivated:

```sh
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Check that the first command reports `Python 3.14.10` before creating `.venv`. If it reports a different version, use the optional pyenv instructions below to select the project's version first.

If you already created `.venv` with Python 3.14.10, skip creating it again: activate it and install the requirements.

The `.venv` directory holds the local interpreter environment and installed packages. Keep it out of version control; share `.python-version` and `requirements.txt` so the environment can be recreated.

## Optional: manage Python with pyenv on macOS and zsh

Use pyenv if you want to install and switch between Python versions. This section is not required for the existing Python 3.14.10 installation.

With [Homebrew](https://brew.sh/) installed, run:

```sh
brew update
brew install pyenv openssl@3 readline sqlite3 xz zlib
```

Python is built from source by pyenv. If Apple's command-line developer tools are missing, run `xcode-select --install` and complete the installation first.

Add these lines to `~/.zshrc` once:

```sh
export PYENV_ROOT="$HOME/.pyenv"
[[ -d "$PYENV_ROOT/bin" ]] && export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init - zsh)"
```

Open a new terminal, or reload the configuration:

```sh
source ~/.zshrc
```

For other operating systems or shells, follow the [pyenv installation guide](https://github.com/pyenv/pyenv#installation).

Once `pyenv --version` works, run these commands from the project directory with any virtual environment deactivated:

```sh
pyenv install -s 3.14.10
pyenv local 3.14.10
python3 --version
command -v python3
```

`pyenv local` writes `.python-version`, which is already included in this project. It selects Python 3.14.10 for this directory without changing your global Python version. Check that `python3 --version` reports `Python 3.14.10` and that `command -v python3` points through pyenv's shims. Then follow the environment creation steps above.

## Check the environment

With `.venv` activated, run:

```sh
python3 --version
command -v python3
python3 -m pip --version
python3 -m pip check
python3 -c 'import numpy; import transformer; print(numpy.__version__)'
```

Expect Python `3.14.10`, NumPy `2.5.5`, and Python and pip paths inside this project's `.venv`. The last command also checks that the model module can be imported.

## Working on the project

Activate the environment each time you open a new terminal in the project directory:

```sh
source .venv/bin/activate
```

Use `python3 -m pip` when installing packages so they go into the active Python environment. Run `deactivate` when you are finished. If your editor asks for an interpreter, select `.venv/bin/python3`.

The implementation is split across:

- `config.py`: model dimensions and random generator configuration.
- `transformer.py`: parameter initialization and the forward pass.
- `utils.py`: initialization, one-hot encoding, softmax, layer normalization, and ReLU.

`Transformer.forward` accepts an RNA string or a batch of equal-length RNA strings and returns an array of shape `(batch_size, sequence_length, d_model)`. A single string returns a batch of size one. `Transformer.forward_single` returns `(sequence_length, d_model)` directly. Set `Config.lookup` to map the bases to token IDs between zero and `vocab_size - 1`. Sequences must be nonempty and no longer than `max_seq_len`. Training and a property prediction head are not implemented yet.

## Run the tests

With the environment activated, install the requirements and run pytest from the project directory:

```sh
python3 -m pip install -r requirements.txt
python3 -m pytest -q
```

The tests preserve the original forward-pass checks for output shape, finite values, and initial layer normalization statistics. They also compare batched output against individual `forward_single` calls on the same model, using batches of one, two, and three equal-length sequences. Both checks run with one and two transformer layers. Each test starts with a fresh random generator seeded to 42.

## If the Python version is wrong

Check `python3 --version` and `command -v python3`. Inside an activated environment, the command should point to this project's `.venv/bin/python3`.

If you chose to use pyenv, also check `pyenv version`. Outside an activated virtual environment, `python3` should resolve through pyenv's shims. If `pyenv` is not found, complete the optional installation and zsh setup above. If pyenv does not recognize the pinned release, run `brew upgrade pyenv` and retry the installation.

An existing `.venv` keeps the Python version it was created with. Changing `.python-version` does not update that environment. To change Python versions, deactivate the old environment, move it aside, select the intended interpreter, and recreate `.venv` with `python3 -m venv .venv` and reinstall the requirements.
