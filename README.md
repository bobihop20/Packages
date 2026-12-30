# 📦 Packages


## 🌟 Highlights

- Monte Carlo simulation code, and complimentary code which might be needed whilst using the function. 
- This package is made to be easy to use with a syntax that is easy to read and follow


## ℹ️ Overview

Packages were built to satisfy my study-requirements and are therefore mainly developed for my and my peers use. However people may use them of course.


### ✍️ Authors

Bobihop20


## 🚀 Usage

*Show off what your software looks like in action! Try to limit it to one-liners if possible and don't delve into API specifics.*

```py
>>> import FreeFunctions.functions as FF
>>> FF.MonteCarlo([("normal", 2, 5)], lambda x: 3*x+10, N=10000)
>>> print(f"{mean:.2f} ± {std:.2f}")

0.06 ± 0.22
```


## ⬇️ Installation

Simple, understandable installation instructions!

```bash
python -m pip install --upgrade git+https://github.com/bobihop20/Packages.git
```

The package needs python 3.13 and uses numpy and matplotlib.pyplot. This is also stated in the pyproject.toml file. 



## 💭 Feedback and Contributing

Add a link to the Discussions tab in your repo and invite users to open issues for bugs/feature requests.

This is also a great place to invite others to contribute in any ways that make sense for your project. Point people to your DEVELOPMENT and/or CONTRIBUTING guides if you have them.
