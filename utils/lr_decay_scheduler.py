def update_lr(max_lr, epoch, total_epochs):
    """Adjusts the learning rate with a warmup phase followed by gradual decay."""

    epoch += 1  # Offset for epoch starting at 0
    warmup_steps = 5
    base_lr = 1e-6
    min_lr = 5e-7
    sigma = 0.5

    if epoch < warmup_steps:
        lr = base_lr + (max_lr - base_lr) * epoch / warmup_steps
    else:
        decay_progress = (epoch - warmup_steps) / max(total_epochs - warmup_steps, 1.0)
        lr = max_lr * (1.0 - decay_progress) ** sigma
        lr = max(lr, min_lr)

    return lr
