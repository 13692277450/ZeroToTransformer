import json
import matplotlib.pyplot as plt

def plot_loss_from_jsonl(json_path, out_img=None):
    steps = []
    losses = []
    lrs = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            steps.append(r["gstep"])  # 优先存 gstep，不是 epoch 内 step
            losses.append(r["loss"])
            lrs.append(r["lr"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    ax1.plot(steps, losses, color="#2060c0", linewidth=1.2, label="train loss")
    ax1.set_ylabel("Loss")
    ax1.set_title("Train Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(steps, lrs, color="#c03020", linewidth=1.2, label="lr")
    ax2.set_xlabel("Global Update Step (gstep)")
    ax2.set_ylabel("LR")
    ax2.set_title("Learning Rate Schedule")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    if out_img:
        plt.savefig(out_img, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

if __name__ == "__main__":
    plot_loss_from_jsonl("loss_logTotal.jsonl", out_img="plot_total.png")
    plot_loss_from_jsonl("loss_log_lora.jsonl", out_img="plot_lora.png")
