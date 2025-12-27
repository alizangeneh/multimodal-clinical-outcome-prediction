import torch
from torch.utils.data import DataLoader

from src.data.image_dataset import ImageDataset
from src.data.tabular_dataset import TabularDataset
from src.data.multimodal_dataset import MultimodalDataset

from src.models.image_encoder import ImageEncoder
from src.models.tabular_encoder import TabularEncoder
from src.models.multimodal_fusion import MultimodalFusionModel

from src.training.metrics import compute_metrics
from src.utils.logger import get_logger


def load_model(config, tabular_input_dim=None):
    modality = config["data"]["modality"]

    if modality == "image":
        model = ImageEncoder(**config["model"]["image_encoder"])

    elif modality == "tabular":
        model = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dims=config["model"]["tabular_encoder"]["hidden_dims"],
            output_dim=1,
            dropout=config["model"]["tabular_encoder"]["dropout"],
            activation=config["model"]["tabular_encoder"]["activation"],
        )

    else:
        image_encoder = ImageEncoder(**config["model"]["image_encoder"])
        tabular_encoder = TabularEncoder(
            input_dim=tabular_input_dim,
            hidden_dims=config["model"]["tabular_encoder"]["hidden_dims"],
            output_dim=config["model"]["tabular_encoder"]["output_dim"],
            dropout=config["model"]["tabular_encoder"]["dropout"],
            activation=config["model"]["tabular_encoder"]["activation"],
        )

        model = MultimodalFusionModel(
            image_encoder=image_encoder,
            tabular_encoder=tabular_encoder,
            fusion_hidden_dims=config["model"]["fusion"]["fusion_hidden_dims"],
            dropout=config["model"]["fusion"]["dropout"],
        )

    model.load_state_dict(torch.load("checkpoints/best_model.pt"))
    return model


def evaluate_model(config):
    logger = get_logger("evaluate")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    modality = config["data"]["modality"]

    if modality == "image":
        dataset = ImageDataset("data/splits/test.csv")

    elif modality == "tabular":
        dataset = TabularDataset(config["data"]["tabular"]["csv_path"])

    else:
        dataset = MultimodalDataset(
            "data/splits/test.csv",
            config["data"]["tabular"]["csv_path"],
        )

    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    tabular_dim = None
    if modality in ["tabular", "multimodal"]:
        tabular_dim = dataset[0]["tabular"].shape[0]

    model = load_model(config, tabular_input_dim=tabular_dim)
    model.to(device)

    metrics = compute_metrics(model, loader, modality, device)

    logger.info("Test Metrics:")
    for k, v in metrics.items():
        logger.info(f"{k}: {v:.4f}")
