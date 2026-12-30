import torch

checkpoints = {
    "9x9": "../checkpoints/latest_model.pt",
    "19x19": "../checkpoints/19x19_go/latest_model.pt",
}

for name, path in checkpoints.items():
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    optimizer = ckpt["optimizer_state_dict"]
    config = ckpt.get("training_config", {})

    print(f"\n{'=' * 15} {name} {'=' * 15}")
    print("Epoch:", ckpt.get("epoch"))
    print("Resume epoch:", ckpt.get("resume_epoch"))
    print("Global step:", ckpt.get("global_step"))
    print("Current LR:", optimizer["param_groups"][0]["lr"])
    print("Optimizer config:", config.get("optimizer"))
    print("Scheduler config:", config.get("scheduler"))