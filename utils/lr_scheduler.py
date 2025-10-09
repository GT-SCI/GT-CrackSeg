def update_lr(max_lr, epoch, total_epochs):
    """
    Implements gradual warmup, if train_steps < warmup_steps, the
    learning rate will be train_steps/warmup_steps * init_lr.
    """

    epoch += 1  # Offset for epoch starting at 0
    warmup_steps = 5
    base_lr = 1e-6
    min_lr = 1e-7
    sigma = 4.0

    if epoch < warmup_steps:
        lr = base_lr + (max_lr - base_lr) * epoch / warmup_steps
    else:
        decay_progress = (epoch - warmup_steps) / max(total_epochs - warmup_steps, 1.0)
        lr = max_lr * (1.0 - decay_progress) ** sigma
        lr = max(lr, min_lr)

    return lr
