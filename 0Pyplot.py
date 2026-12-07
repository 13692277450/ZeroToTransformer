import json
import matplotlib.pyplot as plt

def plot_loss_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    gsteps = [r["gstep"] for r in records]
    losses = [r["loss"] for r in records]
    # lrs = [r["lr"] for r in records]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # 上图：loss
    ax1.plot(gsteps, losses, color="#2060c0", linewidth=1.2, label="train loss")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # # 下图：学习率
    # ax2.plot(gsteps, lrs, color="#c03020", linewidth=1.2, label="lr")
    # ax2.set_xlabel("gstep")
    # ax2.set_ylabel("LR")
    # ax2.set_title("Learning Rate Schedule")
    # ax2.grid(True, alpha=0.3)
    # ax2.legend()

    plt.tight_layout()
    plt.show()
    # 保存图片
    # plt.savefig("loss_plot.png", dpi=300)

if __name__ == "__main__":

    plot_loss_from_json("loss_logTotal.json")
