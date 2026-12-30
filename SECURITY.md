# Security policy

## Supported versions

Security fixes go into the latest version on the `main` branch. Please update before reporting.

## Reporting a vulnerability

Report it privately through GitHub: on the repository's **Security** tab, choose **Report a vulnerability**.
Please do not open a public issue. Include what is affected, how to reproduce it and what an attacker could do
with it. You will get a reply within a week; a fix follows as soon as practical, and you will be credited unless
you prefer otherwise.

## What to keep in mind when using lossaudit

- **lossaudit runs the loss you give it.** `check`, `check_binary`, `ask` and `flip_ratio` call your loss function
  on tensors they create. The package itself opens no files and makes no network connections.
- **The `lossaudit` command runs the Python you give it.** Its `LOSS` argument is evaluated as a Python
  expression or imported from the module you name, and modules in the current directory can be imported, as
  with `python -c`. Run it on code you trust.
- **The examples run code from other libraries.** The scripts in `examples/` import losses from Keras, MONAI, timm
  and others when those are installed. You are trusting the publishers of the libraries you install.
- **The study reads data that you download yourself.** `studies/multilabel_real_data/data.py` names the two public
  data sets and their sources, and checks the files against recorded sha256 hashes before they are used.
