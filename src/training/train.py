import torch
from torch.utils.data import DataLoader

from src.data.image_dataset import ImageDataset
from src.data.tabular_dataset import TabularDataset
from src.data.multimodal_dataset import MultimodalDataset

from src.models.image_encoder import ImageEncoder
from src.models.tabular_encoder import TabularEncoder
from src.models.multimodal_fusion import MultimodalFusionModel
from src.models.losses import get_loss_function

from src.training.metrics import compute_metrics
from src.utils.logger import get_logger


def build_model(config, tabular_input_dim=None):
    modality = config["data"]["modality"]

    if modality == "image":
        image_cfg = config["model"]["image_encoder"]
        model = ImageEncoder(**image_cfg)

    elif modality == "tabular":
        tab_cfg = config["model"]["tabular_encoder"]
        model = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dims=tab_cfg["hidden_dims"],
            output_dim=1,
            dropout=tab_cfg["dropout"],
            activation=tab_cfg["activation"],
        )

    elif modality == "multimodal":
        image_cfg = config["model"]["image_encoder"]
        tab_cfg = config["model"]["tabular_encoder"]
        fusion_cfg = config["model"]["fusion"]

        image_encoder = ImageEncoder(**image_cfg)
        tabular_encoder = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dims=tab_cfg["hidden_dims"],
            output_dim=tab_cfg["output_dim"],
            dropout=tab_cfg["dropout"],
            activation=tab_cfg["activation"],
        )

        model = MultimodalFusionModel(
            image_encoder=image_encoder,
            tabular_encoder=tabular_encoder,
            fusion_hidden_dims=fusion_cfg["fusion_hidden_dims"],
            dropout=fusion_cfg["dropout"],
        )

    else:
        raise ValueError(f"Unsupported modality: {modality}")

    return model


def train_model(config):
    logger = get_logger("train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modality = config["data"]["modality"]

    # -------------------------
    # Dataset & DataLoader
    # -------------------------
    if modality == "image":
        train_dataset = ImageDataset("data/splits/train.csv")
        val_dataset = ImageDataset("data/splits/val.csv")

    elif modality == "tabular":
        train_dataset = TabularDataset(config["data"]["tabular"]["csv_path"])
        val_dataset = TabularDataset(config["data"]["tabular"]["csv_path"])

    elif modality == "multimodal":
        train_dataset = MultimodalDataset(
            "data/splits/train.csv",
            config["data"]["tabular"]["csv_path"],
        )
        val_dataset = MultimodalDataset(
            "data/splits/val.csv",
            config["data"]["tabular"]["csv_path"],
        )

    else:
        raise ValueError("Invalid modality")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
    )

    # -------------------------
    # Model
    # -------------------------
    tabular_dim = None
    if modality in ["tabular", "multimodal"]:
        tabular_dim = train_dataset[0]["tabular"].shape[0]

    model = build_model(config, tabular_input_dim=tabular_dim)
    model.to(device)

    # -------------------------
    # Optimization
    # -------------------------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    criterion = get_loss_function(config["training"]["loss_function"])

    # -------------------------
    # Training loop
    # -------------------------
    best_val_loss = float("inf")

    for epoch in range(config["training"]["num_epochs"]):
        model.train()
        train_losses = []

        for batch in train_loader:
            optimizer.zero_grad()

            if modality == "image":
                outputs = model(batch["image"].to(device))
            elif modality == "tabular":
                outputs = model(batch["tabular"].to(device))
            else:
                outputs = model(
                    image=batch["image"].to(device),
                    tabular=batch["tabular"].to(device),
                )

            labels = batch["label"].to(device)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        val_metrics = compute_metrics(model, val_loader, modality, device)

        logger.info(
            f"Epoch {epoch+1}: "
            f"Train Loss={sum(train_losses)/len(train_losses):.4f}, "
            f"Val AUC={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), "checkpoints/best_model.pt")
