# Neural Networks Project (simple version)

Two files only:
- `nn.py`  : the neural network (plain functions, NumPy only)
- `app.py` : the Streamlit application (4 tabs = the 4 sections of the project)

## Run (Windows, Mac, Linux)
Install Python 3.11 first (python.org). Python 3.13 or newer does not work with these versions.

Windows (use "Command Prompt", not PowerShell):
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Mac / Linux:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The browser opens by itself (http://localhost:8501). The first load can take a minute.
To stop: press Ctrl+C in the terminal. To run it again later: activate the venv and run `streamlit run app.py` (no need to install again).

## Where is each requirement?
| Section | Where |
|---|---|
| 1. Forward propagation | tab 1 (`nn.forward`) |
| 2. Loss, backprop, update, learning rates, gradient check | tab 2 (`nn.loss_per_example`, `nn.cost`, `nn.backward`, `nn.train`, `nn.gradient_check`) |
| 3. Overfitting, L2 penalty, dropout, choosing lambda | tab 3 |
| 4. Classification, split, early stopping, accuracy, confusion matrix | tab 4 (scikit-learn) |
