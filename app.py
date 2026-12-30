"""
app.py - the Streamlit application. Run it with:   streamlit run app.py
One tab for each section of the project. The network code is in nn.py.
Heavy training happens only when a button is pressed; the results are kept in st.session_state.
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import nn


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def curve(h, key="train"):
    """x = iteration number, y = cost (points of an exploded training are hidden)."""
    y = np.array(h[key])
    x = np.arange(len(y)) * h["every"]
    ok = np.isfinite(y) & (y < 1e3)
    return x[ok], y[ok]


def draw_network(net, A, Z, titles, neuron, w_no):
    """Circles = neurons (with their in and out values). Lines = weights (W1, W2, ... with their value): blue = positive, red = negative."""
    sizes = [a.shape[1] for a in A]
    ys = [np.arange(n)[::-1] - (n - 1) / 2 for n in sizes]
    top = max(sizes) / 2 + 0.4
    fig, ax = plt.subplots(figsize=(3.6 * len(sizes), 1.3 * max(sizes) + 1.5))
    w_max = max(np.abs(W).max() for W in net["W"])
    for l, W in enumerate(net["W"]):
        for i, j in np.ndindex(W.shape):
            ax.plot([l, l + 1], [ys[l][i], ys[l + 1][j]], zorder=1, alpha=0.5,
                    color="tab:blue" if W[i, j] >= 0 else "tab:red", lw=0.4 + 2.5 * abs(W[i, j]) / w_max)
            t = 0.5 if W.shape[1] == 1 else 0.25 + 0.5 * j / (W.shape[1] - 1)      # spread the labels along the lines
            ax.text(l + t, (1 - t) * ys[l][i] + t * ys[l + 1][j], f"W{w_no[l][i, j]} = {W[i, j]:.2f}", fontsize=8,
                    ha="center", va="center", zorder=2, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
    for l in range(len(sizes)):
        for k in range(sizes[l]):
            ax.scatter([l], [ys[l][k]], s=2800, color="white", edgecolor="black", zorder=3)
            if l == 0:
                label = f"input {k + 1}\n{A[l][0, k]:.2f}"
            else:
                label = f"{neuron[l][k]}\nin {Z[l - 1][0, k]:.2f}\nout {A[l][0, k]:.2f}"
            ax.text(l, ys[l][k], label, ha="center", va="center", fontsize=8, zorder=4)
        ax.text(l, top, titles[l], ha="center", fontweight="bold", fontsize=12)
    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_ylim(-top, top + 0.6)
    ax.axis("off")
    show(fig)


st.set_page_config(page_title="Neural Networks Project", layout="wide")
st.title("Neural Networks Project")
tab1, tab2, tab3, tab4 = st.tabs(["1. Forward propagation", "2. Loss, backprop, update weights",
                                  "3. Regularization", "4. Classification task"])

# =====================================================================================
# SECTION 1 - Forward propagation
# =====================================================================================
with tab1:
    st.header("Section 1 - Forward propagation")
    st.write("Each neuron multiplies its inputs by the weights, adds the bias, then applies the activation function. "
             "Names: **x1, x2, ...** = the inputs, **h1, h2, ...** = the neurons of the hidden layers, **out** = the output neuron. "
             "**W1, W2, ...** = the weights and **B1, B2, ...** = the biases. "
             "For every neuron: **in** (= z) is the value before the activation, **out** is the value after the activation. "
             "x in the formula = the inputs of the neuron (the inputs of the network for the first layer, the out values of the previous layer after that).")
    st.latex(r"z = (W \times x) + B \qquad\qquad out = activation(z)")

    c1, c2, c3 = st.columns(3)
    n_in = c1.slider("Number of inputs", 1, 5, 3)
    n_hidden = c1.slider("Number of hidden layers", 2, 4, 2)
    n_neu = c2.slider("Neurons in each hidden layer", 2, 4, 3)
    act = c2.selectbox("Activation of the hidden layers", ["relu", "sigmoid", "tanh"])
    out = c3.radio("Output layer", ["linear", "softmax"])
    n_out = 1 if out == "linear" else 3

    sizes = [n_in] + [n_neu] * n_hidden + [n_out]
    titles = ["input"] + [f"hidden layer {i + 1}" for i in range(n_hidden)] + ["output"]
    # names of the neurons: x1, x2 ... | h1, h2, h3 ... (counted over all the hidden layers) | out (or out1, out2, out3)
    neuron = [[f"x{i + 1}" for i in range(n_in)]]
    for l in range(1, n_hidden + 1):
        neuron.append([f"h{(l - 1) * n_neu + k + 1}" for k in range(n_neu)])
    neuron.append(["out"] if n_out == 1 else [f"out{k + 1}" for k in range(n_out)])
    # numbers of the weights (W1, W2, ...) and of the biases (B1, B2, ...), counted over the whole network
    w_no = [np.arange(sizes[l - 1] * sizes[l]).reshape(sizes[l - 1], sizes[l]) + 1 + sum(sizes[k - 1] * sizes[k] for k in range(1, l))
            for l in range(1, len(sizes))]
    b_no = [np.arange(sizes[l]) + 1 + sum(sizes[1:l]) for l in range(1, len(sizes))]
    net1 = nn.make_network(sizes, act, out, seed=1)          # random start weights (this page does not train)
    net1["W"] = [np.round(W, 3) for W in net1["W"]]           # rounded, so the numbers shown give exactly the results shown
    net1["b"] = [np.round(b, 3) for b in net1["b"]]

    st.subheader("1. Enter the input values")
    defaults = [1.0, -0.5, 2.0, 0.3, -1.2]
    cols = st.columns(n_in)
    x = [cols[i].number_input(f"x{i + 1}", value=defaults[i], step=0.1, key=f"x{i}") for i in range(n_in)]

    A, Z, _ = nn.forward(net1, np.array([x]))

    st.subheader("2. The network")
    st.caption("The weights W1, W2, ... and the biases B1, B2, ... are random start numbers (the network is not trained on this page).")
    draw_network(net1, A, Z, titles, neuron, w_no)
    st.write("**Biases B** (one for each neuron, random start values):")
    st.dataframe(pd.DataFrame({"Layer": titles[1:],
                               "Biases": [", ".join(f"B{b_no[l - 1][j]} = {net1['b'][l - 1][0, j]:.3f}" for j in range(sizes[l]))
                                          for l in range(1, len(sizes))]}), hide_index=True)

    st.subheader("3. Step by step: what is multiplied by what")
    st.caption("The numbers are rounded when shown, so the last digit of a result can differ a little from the hand calculation.")
    for l in range(1, len(sizes)):
        lines = []
        for j in range(sizes[l]):
            name = neuron[l][j]
            lab = f"{name} in"
            pad = " " * len(lab)
            prev = [neuron[l - 1][i] if l == 1 else f"{neuron[l - 1][i]} out" for i in range(sizes[l - 1])]
            sym = " + ".join(f"({prev[i]} × W{w_no[l - 1][i, j]})" for i in range(sizes[l - 1])) + f" + B{b_no[l - 1][j]}"
            num = " + ".join(f"({A[l - 1][0, i]:.3f} × {net1['W'][l - 1][i, j]:.3f})" for i in range(sizes[l - 1])) \
                + f" + ({net1['b'][l - 1][0, j]:.3f})"
            text = f"{lab} = {sym}\n{pad} = {num}\n{pad} = {Z[l - 1][0, j]:.4f}"
            if l < len(sizes) - 1:
                text += f"\n{name} out = {act}({Z[l - 1][0, j]:.4f}) = {A[l][0, j]:.4f}"
            elif out == "linear":
                text += f"\n{name} out = {name} in = {A[l][0, j]:.4f}   (linear output: no activation)"
            lines.append(text)
        if out == "softmax" and l == len(sizes) - 1:
            lines.append("output = softmax(" + ", ".join(f"{n} in" for n in neuron[l]) + ") = ("
                         + ", ".join(f"{v:.4f}" for v in A[l][0]) + f")   they add up to {A[l][0].sum():.2f}")
        with st.container(border=True):
            where = "the inputs" if l == 1 else f"the out values of {titles[l - 1]}"
            ws = [f"W{n}" for n in (w_no[l - 1].min(), w_no[l - 1].max())]
            bs = [f"B{n}" for n in (b_no[l - 1].min(), b_no[l - 1].max())]
            st.markdown(f"**{titles[l]}** ({', '.join(neuron[l])}): takes {where}, multiplies them by "
                        f"{' to '.join(dict.fromkeys(ws))}, adds {' to '.join(dict.fromkeys(bs))}"
                        + (f", then applies {act}" if l < len(sizes) - 1 else ""))
            st.code("\n\n".join(lines))

# =====================================================================================
# SECTION 2 - Loss, backpropagation, update weights
# =====================================================================================
with tab2:
    st.header("Section 2 - Loss, backpropagation and weight update")
    X2, y2 = nn.make_data(60, 0.05, 0)                    # 60 points of y = sin(x) + a little noise

    st.write("Data of this section: 60 points of y = sin(x) + a little noise. x is the input and d (the true value) is the answer we want.")
    st.subheader("1. Loss of one example and cost of the dataset")
    st.write("Loss of ONE example (MSE). Names: y = the output of the network (the prediction), d = the true value (the target).")
    st.latex(r"E = \frac{1}{2}\,(target - output)^2 = \frac{1}{2}\,(d - y)^2")
    pred = nn.predict(nn.make_network([1, 8, 8, 1], "tanh", "linear", seed=0), X2)    # an untrained network
    losses = nn.loss_per_example(pred, y2)
    k = st.slider("Choose one example", 1, 60, 1) - 1
    st.write(f"x = {X2[k, 0]:.3f},  d (true value) = {y2[k, 0]:.3f},  y (prediction) = {pred[k, 0]:.3f}")
    st.write(f"Loss = 1/2 × (d - y)^2 = 1/2 × ({y2[k, 0]:.3f} - ({pred[k, 0]:.3f}))^2 = **{losses[k]:.4f}**")
    st.write(f"Cost = the average of the losses of all the 60 examples = **{losses.mean():.4f}**")

    st.subheader("2. Backpropagation with the chain rule (a small example)")
    st.write("Backpropagation starts from the output and goes backwards, multiplying the small derivatives one after the other (chain rule). "
             "We use a small network: 2 inputs, 2 hidden layers with 2 neurons each (tanh), and 1 output (linear), with one example.")
    d_t = 0.8                                                     # the true value of the example (chosen by us)
    small = nn.make_network([2, 2, 2, 1], "tanh", "linear", seed=0)
    small["W"] = [np.array([[0.4, -0.3], [0.2, 0.5]]),            # W1 W2 / W3 W4  (x1, x2 -> h1, h2)
                  np.array([[0.6, -0.2], [0.3, 0.7]]),            # W5 W6 / W7 W8  (h1, h2 -> h3, h4)
                  np.array([[0.5], [-0.4]])]                      # W9 / W10       (h3, h4 -> out)
    small["b"] = [np.array([[0.1, -0.1]]), np.array([[0.05, 0.2]]), np.array([[0.1]])]      # B1 B2 / B3 B4 / B5
    X_t, y_t = np.array([[0.5, -0.3]]), np.array([[d_t]])
    A_t, Z_t, M_t = nn.forward(small, X_t)
    sz = [2, 2, 2, 1]
    w_no2 = [np.arange(sz[l - 1] * sz[l]).reshape(sz[l - 1], sz[l]) + 1 + sum(sz[k - 1] * sz[k] for k in range(1, l)) for l in range(1, 4)]
    wv = {int(w_no2[l][idx]): small["W"][l][idx] for l in range(3) for idx in np.ndindex(small["W"][l].shape)}   # wv[5] = W5 ...
    bv = dict(enumerate(np.concatenate([bb[0] for bb in small["b"]]), start=1))                                    # bv[3] = B3 ...
    st.write("The numbers are a start that we chose ourselves (the network is not trained here): x1 = 0.5, x2 = -0.3, d = 0.8. "
             "The weights are written on the lines and the biases below.")
    draw_network(small, A_t, Z_t, ["input", "hidden layer 1", "hidden layer 2", "output"],
                 [["x1", "x2"], ["h1", "h2"], ["h3", "h4"], ["out"]], w_no2)
    st.caption("Biases: " + ", ".join(f"B{k} = {v}" for k, v in bv.items()) + "   (B1, B2 in h1, h2 | B3, B4 in h3, h4 | B5 in out)")

    x1, x2 = A_t[0][0]
    h1o, h2o, h3o, h4o = A_t[1][0, 0], A_t[1][0, 1], A_t[2][0, 0], A_t[2][0, 1]
    h1i, h2i, h3i, h4i = Z_t[0][0, 0], Z_t[0][0, 1], Z_t[1][0, 0], Z_t[1][0, 1]
    oi, out = Z_t[2][0, 0], A_t[3][0, 0]
    st.code(f"h1 in = (x1 × W1) + (x2 × W3) + B1 = ({x1} × {wv[1]}) + ({x2} × {wv[3]}) + ({bv[1]}) = {h1i:.4f}      h1 out = tanh(h1 in) = {h1o:.4f}\n"
            f"h2 in = (x1 × W2) + (x2 × W4) + B2 = ({x1} × {wv[2]}) + ({x2} × {wv[4]}) + ({bv[2]}) = {h2i:.4f}      h2 out = tanh(h2 in) = {h2o:.4f}\n"
            f"h3 in = (h1 out × W5) + (h2 out × W7) + B3 = ({h1o:.4f} × {wv[5]}) + ({h2o:.4f} × {wv[7]}) + ({bv[3]}) = {h3i:.4f}      h3 out = tanh(h3 in) = {h3o:.4f}\n"
            f"h4 in = (h1 out × W6) + (h2 out × W8) + B4 = ({h1o:.4f} × {wv[6]}) + ({h2o:.4f} × {wv[8]}) + ({bv[4]}) = {h4i:.4f}      h4 out = tanh(h4 in) = {h4o:.4f}\n"
            f"out in = (h3 out × W9) + (h4 out × W10) + B5 = ({h3o:.4f} × {wv[9]}) + ({h4o:.4f} × {wv[10]}) + ({bv[5]}) = {oi:.4f}      out = out in = {out:.4f}  (linear)\n"
            f"E = 1/2 × (d - out)^2 = 1/2 × ({d_t} - ({out:.4f}))^2 = {0.5 * (d_t - out) ** 2:.4f}")
    st.write("It starts from the derivative of the loss with respect to the output:")
    st.latex(r"\frac{\partial E}{\partial y} = output - target = y - d")
    dE_dout = out - d_t
    st.code(f"dE/dout = out - d = {out:.4f} - {d_t} = {dE_dout:.4f}\n"
            f"dout/dout_in = 1       (linear output)")

    st.write("**The weight W9** (h3 to out, the last layer):")
    st.latex(r"\frac{\partial E}{\partial W_9} = \frac{\partial E}{\partial out} \times \frac{\partial out}{\partial out\ in} \times \frac{\partial out\ in}{\partial W_9}")
    g9 = dE_dout * 1 * h3o
    st.code(f"dout_in/dW9 = h3 out = {h3o:.4f}\n"
            f"dE/dW9 = ({dE_dout:.4f}) × (1) × ({h3o:.4f}) = {g9:.4f}")

    st.write("**The weight W5** (h1 to h3, one layer back):")
    st.latex(r"\frac{\partial E}{\partial W_5} = \frac{\partial E}{\partial out} \times \frac{\partial out}{\partial out\ in} \times \frac{\partial out\ in}{\partial h3\ out} \times \frac{\partial h3\ out}{\partial h3\ in} \times \frac{\partial h3\ in}{\partial W_5}")
    s3, s4 = 1 - h3o ** 2, 1 - h4o ** 2                    # derivative of tanh = 1 - out^2
    g5 = dE_dout * 1 * wv[9] * s3 * h1o
    st.code(f"dout_in/dh3_out = W9 = {wv[9]}\n"
            f"dh3_out/dh3_in = 1 - tanh^2 = 1 - {h3o:.4f}^2 = {s3:.4f}\n"
            f"dh3_in/dW5 = h1 out = {h1o:.4f}\n"
            f"dE/dW5 = ({dE_dout:.4f}) × (1) × ({wv[9]}) × ({s3:.4f}) × ({h1o:.4f}) = {g5:.4f}")

    st.write("**The weight W1** (x1 to h1, two layers back). h1 out goes to BOTH h3 and h4, so we add the two paths:")
    st.latex(r"\frac{\partial E}{\partial W_1} = \frac{\partial E}{\partial out} \times \frac{\partial out}{\partial out\ in} \times "
             r"\Big[ \Big(\frac{\partial out\ in}{\partial h3\ out} \frac{\partial h3\ out}{\partial h3\ in} \frac{\partial h3\ in}{\partial h1\ out}\Big) + "
             r"\Big(\frac{\partial out\ in}{\partial h4\ out} \frac{\partial h4\ out}{\partial h4\ in} \frac{\partial h4\ in}{\partial h1\ out}\Big) \Big] \times "
             r"\frac{\partial h1\ out}{\partial h1\ in} \times \frac{\partial h1\ in}{\partial W_1}")
    p3 = wv[9] * s3 * wv[5]
    p4 = wv[10] * s4 * wv[6]
    s1 = 1 - h1o ** 2
    g1 = dE_dout * 1 * (p3 + p4) * s1 * x1
    st.code(f"path through h3: W9 × (1 - h3 out^2) × W5 = ({wv[9]}) × ({s3:.4f}) × ({wv[5]}) = {p3:.4f}\n"
            f"path through h4: W10 × (1 - h4 out^2) × W6 = ({wv[10]}) × ({s4:.4f}) × ({wv[6]}) = {p4:.4f}\n"
            f"sum of the two paths = {p3 + p4:.4f}\n"
            f"dh1_out/dh1_in = 1 - tanh^2 = 1 - {h1o:.4f}^2 = {s1:.4f}\n"
            f"dh1_in/dW1 = x1 = {x1}\n"
            f"dE/dW1 = ({dE_dout:.4f}) × (1) × ({p3 + p4:.4f}) × ({s1:.4f}) × ({x1}) = {g1:.4f}")

    st.subheader("3. Gradient check")
    st.write("To be sure that the chain rule is right, we move a weight by a tiny step (0.0001) up and down, and see how much E changes. "
             "It must give the same number as the backprop:")
    step = 0.0001

    def E_with(layer, idx, delta):
        net_c = copy.deepcopy(small)
        net_c["W"][layer][idx] += delta
        return nn.cost(net_c, X_t, y_t)

    up9, down9 = E_with(2, (0, 0), step), E_with(2, (0, 0), -step)
    up1, down1 = E_with(0, (0, 0), step), E_with(0, (0, 0), -step)
    st.code(f"W9:  E with W9 + {step} = {up9:.6f}    E with W9 - {step} = {down9:.6f}\n"
            f"     ({up9:.6f} - {down9:.6f}) / (2 × {step}) = {(up9 - down9) / (2 * step):.4f}     backprop: {g9:.4f}\n"
            f"W1:  E with W1 + {step} = {up1:.6f}    E with W1 - {step} = {down1:.6f}\n"
            f"     ({up1:.6f} - {down1:.6f}) / (2 × {step}) = {(up1 - down1) / (2 * step):.4f}     backprop: {g1:.4f}")
    st.write("The button does the same for every weight and bias of the network (10 weights and 5 biases), "
             "using the real backprop function of the project (nn.py):")
    if st.button("Run gradient check"):
        rows = nn.gradient_check(small, X_t, y_t, eps=step)
        names = [f"W{k}" for k in range(1, 11)] + [f"B{k}" for k in range(1, 6)]
        worst = max(abs(a - b) for _, a, b in rows)
        (st.success if worst < 1e-6 else st.error)(f"Biggest difference: {worst:.1e}")
        st.dataframe(pd.DataFrame({"weight": names, "backprop": [r[1] for r in rows],
                                   "numerical": [r[2] for r in rows]}), hide_index=True)

    st.subheader("4. Backpropagation and one weight update")
    st.write("Same network and same example as above. Backpropagation gives dE/dW = how much the cost E changes when a weight changes. "
             "The update rule then moves every weight in the opposite direction of its gradient:")
    st.latex(r"W_{new} = W_{old} - \eta \times \frac{\partial E}{\partial W}")
    eta = st.select_slider("Learning rate (eta) of this step", [0.001, 0.01, 0.03, 0.1, 0.3], value=0.1)
    dW_s, db_s = nn.backward(small, A_t, Z_t, M_t, y_t)           # backpropagation (the real function of nn.py)
    names4, olds, grads = [], [], []
    for l in range(3):
        for idx in np.ndindex(small["W"][l].shape):
            names4.append(f"W{int(w_no2[l][idx])}")
            olds.append(small["W"][l][idx])
            grads.append(dW_s[l][idx])
    for k, (bb, gg) in enumerate(zip(np.concatenate([x[0] for x in small["b"]]), np.concatenate([x[0] for x in db_s])), start=1):
        names4.append(f"B{k}")
        olds.append(bb)
        grads.append(gg)
    st.dataframe(pd.DataFrame({
        "weight": names4, "W old": [round(o, 4) for o in olds], "dE/dW": [round(g, 4) for g in grads],
        "W new = W old - (eta × dE/dW)": [f"{o:.4f} - ({eta} × ({g:.4f})) = {o - eta * g:.4f}" for o, g in zip(olds, grads)]}),
        hide_index=True)
    net_after = {**small, "W": [W - eta * g for W, g in zip(small["W"], dW_s)], "b": [bb - eta * g for bb, g in zip(small["b"], db_s)]}
    st.write(f"E before this step: {nn.cost(small, X_t, y_t):.4f}  ->  after updating all the weights and biases: {nn.cost(net_after, X_t, y_t):.4f}")

    st.subheader("5. Gradient descent and learning rates")
    st.write("Now a bigger network (2 hidden layers of 8 neurons) learns the 60 points of y = sin(x) + noise. "
             "We repeat the step above 1000 times, each repetition (iteration) = forward, cost, backpropagation, update:")
    lrs = st.multiselect("Learning rates to compare", [0.001, 0.01, 0.03, 0.1, 0.3, 1.0], default=[0.001, 0.03, 1.0])
    iters = 1000                                   # every learning rate is trained for 1000 iterations
    if st.button("Train"):
        res = {}
        for lr in sorted(lrs):
            res[lr] = nn.train(nn.make_network([1, 8, 8, 1], "tanh", "linear", seed=0), X2, y2, lr, iters)
        st.session_state["s2"] = res
        st.session_state["s2_cfg"] = (tuple(sorted(lrs)), iters)
    if "s2" in st.session_state:
        if st.session_state.get("s2_cfg") != (tuple(sorted(lrs)), iters):
            st.warning("You changed the settings. The chart does not change until you press the Train button again.")
        fig, ax = plt.subplots(figsize=(7, 4))
        for lr, h in st.session_state["s2"].items():
            ax.plot(*curve(h), label=f"learning rate {lr}" + (" (exploded)" if h["exploded"] else ""))
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("cost")
        ax.legend()
        show(fig)
        st.dataframe(pd.DataFrame([{"learning rate": lr, "final cost": "exploded" if h["exploded"] else round(h["train"][-1], 4)}
                                   for lr, h in st.session_state["s2"].items()]))
        st.write("Too small: the cost goes down very slowly. Good: it goes down fast. Too big: it explodes.")

# =====================================================================================
# SECTION 3 - Regularization
# =====================================================================================
with tab3:
    st.header("Section 3 - Regularization")
    st.write("A big network (2 hidden layers of 40 neurons) learns only 15 noisy points of y = sin(x). It starts to memorize them: "
             "the training error keeps falling but the validation error rises. This is **overfitting**. "
             "Regularization fights it. Choose ONE method, then press Train: the chart compares it with the network "
             "without regularization.")
    Xtr, ytr = nn.make_data(15, 0.3, 0)                   # training data
    Xva, yva = nn.make_data(200, 0.3, 100)                # validation data (never trained on)
    its = 20000                                           # iterations of every training

    method = st.radio("Regularization method", ["L1 penalty", "L2 penalty", "Dropout"], horizontal=True)
    if method != "Dropout":
        lam = st.select_slider("Penalty strength (lambda)", [0.0001, 0.001, 0.01, 0.1], value=0.001)
        drop, setting = 0.0, lam
        if method == "L1 penalty":
            st.write("L1 penalty: lambda x (sum of the absolute weights) is added to the cost, so many weights move close to zero.")
        else:
            st.write("L2 penalty: lambda x (sum of the squared weights) is added to the cost, so the weights stay small.")
    else:
        lam = 0.0
        drop = st.slider("Dropout rate", 0.05, 0.6, 0.3, step=0.05)
        setting = drop
        st.write("Dropout: at every training step this part of the hidden neurons is switched off at random.")

    def fit(l1=0.0, l2=0.0, dropout=0.0):
        net = nn.make_network([1, 40, 40, 1], "tanh", "linear", seed=0)
        return nn.train(net, Xtr, ytr, 0.1, its, l1, l2, dropout, Xva, yva)

    if st.button("Train both: without regularization and with your settings"):
        with st.spinner("Training..."):
            h_a = fit()
            h_b = fit(l1=lam if method == "L1 penalty" else 0.0, l2=lam if method == "L2 penalty" else 0.0, dropout=drop)
        st.session_state["s3"] = (h_a, h_b, (method, setting))
    if "s3" in st.session_state:
        h_a, h_b, cfg = st.session_state["s3"]
        st.info(f"The chart below is for: {cfg[0]}, {'dropout rate' if cfg[0] == 'Dropout' else 'lambda'} = {cfg[1]}")
        if cfg != (method, setting):
            st.warning("You changed the settings. The chart does not change until you press the Train button again.")
        if h_a["val"][-1] > 1.2 * min(h_a["val"]):
            st.warning(f"Overfitting: the validation error was {min(h_a['val']):.3f} at its best, then rose to "
                       f"{h_a['val'][-1]:.3f}, while the training error fell to {h_a['train'][-1]:.3f}.")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(*curve(h_a, "train"), color="gray", label="training, no regularization")
        ax.plot(*curve(h_a, "val"), color="gray", ls="--", label="validation, no regularization")
        ax.plot(*curve(h_b, "train"), color="blue", label="training, regularized")
        ax.plot(*curve(h_b, "val"), color="orange", ls="--", label="validation, regularized")
        xv, yv = curve(h_a, "val")
        ax.plot(xv[yv.argmin()], yv.min(), "ro", label="lowest validation error (no regularization)")
        ax.axvspan(xv[yv.argmin()], xv.max(), color="red", alpha=0.08, label="overfitting zone")
        ax.set_title("Training and validation error")
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("error")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        fig.tight_layout()
        show(fig)
        st.caption("Overfitting = in the red zone, the gray dashed line (validation) goes UP while the gray solid line (training) keeps going DOWN. "
                   "A good regularization keeps the orange dashed line (validation) low and flat.")
        m1, m2 = st.columns(2)
        m1.metric("Final validation error, no regularization", f"{h_a['val'][-1]:.3f}")
        m2.metric("Final validation error, regularized", f"{h_b['val'][-1]:.3f}")

    st.subheader("How do different strengths change the result?")
    kind = "L1" if method == "L1 penalty" else "L2"       # with Dropout selected, the table uses L2
    st.write(f"We train the network with several values of lambda (the {kind} penalty strength) and compare the VALIDATION error. "
             "The best lambda is the one with the lowest validation error (lambda = 0 means no penalty).")
    if st.button("Try several values of lambda"):
        rows = []
        with st.spinner("Training 5 networks..."):
            for v in [0.0, 0.0001, 0.001, 0.01, 0.1]:
                h = fit(l1=v) if kind == "L1" else fit(l2=v)
                rows.append({"lambda": v, "training error": round(h["train"][-1], 4), "validation error": round(h["val"][-1], 4)})
        st.session_state["s3_lambda_" + kind] = rows
    if "s3_lambda_" + kind in st.session_state:
        rows = st.session_state["s3_lambda_" + kind]
        st.write(f"Results for the {kind} penalty:")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        best = min(rows, key=lambda r: r["validation error"])
        st.success(f"The best lambda is {best['lambda']} (validation error {best['validation error']})")

# =====================================================================================
# SECTION 4 - Classification task (scikit-learn)
# =====================================================================================
with tab4:
    st.header("Section 4 - Classification task")
    st.write("Training set = the network learns from it. Validation set = we watch it to know when to stop (early stopping). "
             "Test set = used once at the end to measure the real accuracy.")
    st.write("Dataset: **Iris** (150 flowers, 4 measurements for each flower, 3 classes: setosa, versicolor, virginica). "
             "Classifier: a neural network with 2 hidden layers of 16 neurons (scikit-learn MLPClassifier). "
             "Early stopping: the training stops when the validation loss did not improve for 15 epochs in a row, "
             "and we keep the best network.")
    ds, neurons, lr4, max_epochs, patience = "Iris", 16, 0.01, 300, 15

    data = load_iris()                                     # split: 70% train, 15% validation, 15% test
    X_rest, X_test, y_rest, y_test = train_test_split(data.data, data.target, test_size=0.15, stratify=data.target, random_state=0)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.15 / 0.85, stratify=y_rest, random_state=0)
    st.write(f"Training: {len(y_train)} examples, validation: {len(y_val)}, test: {len(y_test)}")

    if st.button("Train classifier"):
        scaler = StandardScaler().fit(X_train)             # scale the numbers (using the training data only)
        Xt, Xv = scaler.transform(X_train), scaler.transform(X_val)
        model = MLPClassifier(hidden_layer_sizes=(neurons, neurons), learning_rate_init=lr4, batch_size=16, random_state=0)
        classes = np.unique(y_train)
        hist = {"train loss": [], "val loss": []}
        best_loss, best_epoch, best_model, waited = 1e9, 0, None, 0
        with st.spinner("Training..."):
            for epoch in range(1, max_epochs + 1):
                model.partial_fit(Xt, y_train, classes=classes)             # one epoch
                p_t, p_v = model.predict_proba(Xt), model.predict_proba(Xv)
                hist["train loss"].append(log_loss(y_train, p_t, labels=classes))
                hist["val loss"].append(log_loss(y_val, p_v, labels=classes))
                if hist["val loss"][-1] < best_loss:                        # early stopping
                    best_loss, best_epoch, best_model, waited = hist["val loss"][-1], epoch, copy.deepcopy(model), 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
        y_pred = best_model.predict(scaler.transform(X_test))               # the test set is used once
        st.session_state["s4"] = dict(ds=ds, model=best_model, scaler=scaler, hist=hist, best=best_epoch,
                                      acc=accuracy_score(y_test, y_pred), cm=confusion_matrix(y_test, y_pred),
                                      X_test=X_test, y_test=y_test, features=list(data.feature_names),
                                      classes=list(data.target_names))

    if "s4" in st.session_state:
        r = st.session_state["s4"]
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Test accuracy ({r['ds']})", f"{r['acc'] * 100:.1f} %")
        m2.metric("Epochs trained", len(r["hist"]["val loss"]))
        m3.metric("Best epoch (kept by early stopping)", r["best"])

        left, right = st.columns([2, 1])
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(r["hist"]["train loss"], label="training")
        ax.plot(r["hist"]["val loss"], label="validation")
        ax.axvline(r["best"] - 1, color="green", ls=":", label="best epoch (early stopping)")
        ax.set_title("loss")
        ax.set_xlabel("epoch")
        ax.legend()
        left.write("Training history")
        left.pyplot(fig)
        plt.close(fig)

        cm = r["cm"]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(r["classes"])))
        ax.set_xticklabels(r["classes"], rotation=30)
        ax.set_yticks(range(len(r["classes"])))
        ax.set_yticklabels(r["classes"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        right.write("Confusion matrix (test set)")
        right.pyplot(fig)
        plt.close(fig)

        st.subheader("Run a prediction")
        idx = int(st.number_input("Start from this test example", 0, len(r["X_test"]) - 1, 0))
        st.write(f"True class of this example: **{r['classes'][r['y_test'][idx]]}**. You can change the values.")
        cols = st.columns(4)
        values = [cols[j % 4].number_input(name, value=float(r["X_test"][idx, j]), format="%.3f", key=f"{r['ds']}_{idx}_{j}")
                  for j, name in enumerate(r["features"])]
        if st.button("Predict"):
            proba = r["model"].predict_proba(r["scaler"].transform([values]))[0]
            st.success(f"Predicted class: {r['classes'][int(np.argmax(proba))]} (probability {proba.max() * 100:.1f} %)")
