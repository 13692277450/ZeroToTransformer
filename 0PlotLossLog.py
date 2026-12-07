import json
import plotext as plt

def plot_loss(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    xs = [r["gstep"] for r in records]
    ys = [r["loss"] for r in records]

    fig = plt.figure
    signal = fig.signal(xs, ys)
    signal.lines()
    signal.label("Train Loss")
    fig.draw(signal)
    fig.plot_size(100, 32)
    fig.show()

if __name__ == "__main__":
    plot_loss("loss_log.json")
