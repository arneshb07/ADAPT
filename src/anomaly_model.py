from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


class AnomalyDetector:
    """
    ADAPT anomaly detector.

    Uses higher-resolution pretrained ResNet18 layer2 features and a memory bank of
    known-good training patches to score unusual image regions.

    Public methods:
        fit(training_folder) -> number of training images
        score_image(image) -> image-level anomaly score
        get_anomaly_map(image) -> uint8 grayscale anomaly map
        predict_image(image) -> dict containing anomaly_score and anomaly_map

    Accepted image inputs:
        - File path
        - PIL Image
        - NumPy image array (OpenCV arrays are treated as BGR)
    """

    IMAGE_SIZE = 224
    MAX_MEMORY_PATCHES = 4000
    DISTANCE_BATCH_SIZE = 64

    IMAGE_EXTENSIONS = {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
    }

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)

        self.feature_extractor = torch.nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
        ).to(self.device)

        self.feature_extractor.eval()

        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad = False

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 3, 1, 1)

        self.memory_bank = None
        self.training_count = 0
        self.is_fitted = False
        self.last_score = None
        self.last_map = None
        self.last_foreground_mask = None

    def _load_image(self, image):
        """Return an RGB uint8 NumPy image."""

        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                return np.asarray(img.convert("RGB")).copy()

        if isinstance(image, Image.Image):
            return np.asarray(image.convert("RGB")).copy()

        if isinstance(image, np.ndarray):
            array = image

            if array.size == 0:
                raise ValueError("The supplied image is empty.")

            if array.ndim == 2:
                array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)

            elif array.ndim == 3 and array.shape[2] == 4:
                array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)

            elif array.ndim == 3 and array.shape[2] == 3:
                # NumPy arrays are interpreted as OpenCV BGR images.
                array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)

            else:
                raise ValueError(
                    "Expected a grayscale, BGR, or BGRA image array."
                )

            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)

            return np.ascontiguousarray(array)

        raise TypeError(
            "Image must be a file path, PIL Image, or NumPy array."
        )

    @staticmethod
    def _find_foreground_crop(rgb):
        """
        Find the main bright object against a dark background.

        This is intended for the current dark-background metal-nut images.
        If segmentation is uncertain, it safely falls back to the full image.
        Returns crop bounds and the crop's position inside a square canvas.
        """
        height, width = rgb.shape[:2]

        def fallback():
            side = max(height, width)
            pad_x = (side - width) // 2
            pad_y = (side - height) // 2
            square = np.zeros((side, side, 3), dtype=np.uint8)
            square[pad_y:pad_y + height, pad_x:pad_x + width] = rgb
            foreground_mask = np.ones((height, width), dtype=bool)
            return (
                square,
                (0, 0, side, side),
                (0, 0, width, height, pad_x, pad_y, side),
                foreground_mask,
            )

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu separates the relatively bright metal part from the dark background.
        _, mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Clean small speckles and connect nearby edges in the part silhouette.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return fallback()

        component_areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + int(np.argmax(component_areas))
        area = int(stats[largest_label, cv2.CC_STAT_AREA])

        # Avoid cropping based on a tiny highlight or an unreliable threshold.
        if area < 0.04 * height * width or area > 0.98 * height * width:
            return fallback()

        component = (labels == largest_label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return fallback()

        x, y, box_w, box_h = cv2.boundingRect(max(contours, key=cv2.contourArea))

        # Add modest margin so the part's outer edge is not clipped.
        margin = max(4, int(0.06 * max(box_w, box_h)))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(width, x + box_w + margin)
        y1 = min(height, y + box_h + margin)
        crop = rgb[y0:y1, x0:x1]

        crop_h, crop_w = crop.shape[:2]
        side = max(crop_h, crop_w)
        square = np.zeros((side, side, 3), dtype=np.uint8)
        pad_x = (side - crop_w) // 2
        pad_y = (side - crop_h) // 2
        square[pad_y:pad_y + crop_h, pad_x:pad_x + crop_w] = crop

        transform = (x0, y0, x1, y1, pad_x, pad_y, side)
        foreground_mask = labels == largest_label
        return square, (0, 0, side, side), transform, foreground_mask

    def _prepare_tensor(self, image):
        """Crop the foreground part, pad it to square, then normalize for ResNet18."""
        rgb = self._load_image(image)
        original_height, original_width = rgb.shape[:2]

        square, _, transform, foreground_mask = self._find_foreground_crop(rgb)
        resized = cv2.resize(
            square,
            (self.IMAGE_SIZE, self.IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )

        tensor = torch.from_numpy(resized.copy())
        tensor = tensor.permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)
        tensor = (tensor - self.mean) / self.std

        return tensor, (original_height, original_width), transform, foreground_mask

    @torch.inference_mode()
    def _extract_features(self, image):
        """Extract normalized spatial feature vectors."""

        tensor, original_size, transform, foreground_mask = self._prepare_tensor(image)
        features = self.feature_extractor(tensor)

        # Shape: [1, channels, feature_height, feature_width]
        features = F.normalize(features, p=2, dim=1)

        # Shape: [number_of_patches, channels]
        patches = features[0].permute(1, 2, 0).reshape(
            -1, features.shape[1]
        )

        return patches, features.shape[-2:], original_size, transform, foreground_mask

    def fit(self, training_folder):
        """
        Build the memory bank from known-good training images only.

        Returns the number of successfully processed training images.
        """

        folder = Path(training_folder)

        if not folder.is_dir():
            raise FileNotFoundError(
                f"Training folder does not exist: {folder}"
            )

        image_paths = sorted(
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in self.IMAGE_EXTENSIONS
        )

        if not image_paths:
            raise ValueError(
                f"No supported training images found in: {folder}"
            )

        all_patches = []
        successful_images = 0

        for path in image_paths:
            try:
                patches, _, _, _, _ = self._extract_features(path)
                all_patches.append(patches.cpu())
                successful_images += 1
            except Exception as exc:
                print(
                    f"Skipping unreadable training image "
                    f"{path}: {exc}"
                )

        if not all_patches:
            raise ValueError(
                "No training images could be processed successfully."
            )

        patch_bank = torch.cat(all_patches, dim=0)

        # Deterministic memory-bank reduction for CPU practicality.
        if patch_bank.shape[0] > self.MAX_MEMORY_PATCHES:
            generator = torch.Generator().manual_seed(42)
            indices = torch.randperm(
                patch_bank.shape[0],
                generator=generator,
            )[:self.MAX_MEMORY_PATCHES]

            patch_bank = patch_bank[indices]

        self.memory_bank = patch_bank.to(self.device)
        self.training_count = successful_images
        self.is_fitted = True

        print(
            f"Anomaly detector fitted using {successful_images} "
            f"normal images; memory bank contains "
            f"{len(self.memory_bank)} patches."
        )

        return successful_images

    @torch.inference_mode()
    def _calculate_map(self, image):
        """Return a floating-point anomaly map at original image size."""

        if not self.is_fitted or self.memory_bank is None:
            raise RuntimeError(
                "The detector is not fitted. "
                "Call fit(training_folder) first."
            )

        patches, feature_size, original_size, transform, foreground_mask = (
            self._extract_features(image)
        )

        patch_distances = []

        for start in range(
            0, patches.shape[0], self.DISTANCE_BATCH_SIZE
        ):
            batch = patches[start:start + self.DISTANCE_BATCH_SIZE]

            distances = torch.cdist(
                batch.unsqueeze(0),
                self.memory_bank.unsqueeze(0),
                p=2,
            ).squeeze(0)

            nearest_distances = distances.min(dim=1).values
            patch_distances.append(nearest_distances)

        distances = torch.cat(patch_distances)

        feature_height, feature_width = feature_size
        distance_map = distances.reshape(
            1, 1, feature_height, feature_width
        )

        # First restore the anomaly map to the square model-input canvas.
        square_map = F.interpolate(
            distance_map,
            size=(self.IMAGE_SIZE, self.IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0].detach().cpu().numpy().astype(np.float32)

        original_height, original_width = original_size
        anomaly_map = np.zeros(
            (original_height, original_width), dtype=np.float32
        )

        # Map only the cropped part area back to its location in the original image.
        # The background remains zero rather than being highlighted as anomalous.
        x0, y0, x1, y1, pad_x, pad_y, side = transform
        crop_w = x1 - x0
        crop_h = y1 - y0
        sx0 = int(round(pad_x * self.IMAGE_SIZE / side))
        sy0 = int(round(pad_y * self.IMAGE_SIZE / side))
        sx1 = int(round((pad_x + crop_w) * self.IMAGE_SIZE / side))
        sy1 = int(round((pad_y + crop_h) * self.IMAGE_SIZE / side))
        sx0 = max(0, min(self.IMAGE_SIZE - 1, sx0))
        sy0 = max(0, min(self.IMAGE_SIZE - 1, sy0))
        sx1 = max(sx0 + 1, min(self.IMAGE_SIZE, sx1))
        sy1 = max(sy0 + 1, min(self.IMAGE_SIZE, sy1))

        cropped_map = square_map[sy0:sy1, sx0:sx1]
        if cropped_map.size:
            restored_crop = cv2.resize(
                cropped_map,
                (crop_w, crop_h),
                interpolation=cv2.INTER_LINEAR,
            )
            anomaly_map[y0:y1, x0:x1] = restored_crop

        # Exclude background from both visualization and image-level scoring.
        if foreground_mask.shape != anomaly_map.shape:
            foreground_mask = cv2.resize(
                foreground_mask.astype(np.uint8),
                (original_width, original_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        anomaly_map[~foreground_mask] = 0.0
        self.last_foreground_mask = foreground_mask

        if not np.isfinite(anomaly_map).all():
            raise ValueError(
                "The anomaly map contains invalid numeric values."
            )

        return anomaly_map

    @staticmethod
    def _to_display_map(raw_map, foreground_mask=None):
        """Normalize only foreground scores; reserve 0 for background."""
        if foreground_mask is None or foreground_mask.shape != raw_map.shape:
            foreground_mask = np.ones(raw_map.shape, dtype=bool)

        values = raw_map[foreground_mask]
        display_map = np.zeros(raw_map.shape, dtype=np.uint8)
        if values.size == 0:
            return display_map

        # Robust percentile scaling reduces the effect of a few extreme pixels.
        low, high = np.percentile(values, [2, 98])
        if high - low < 1e-8:
            display_map[foreground_mask] = 1
            return display_map

        normalized = np.clip((raw_map - low) / (high - low), 0.0, 1.0)
        # Values 1..255 on the part; 0 is kept exclusively for background.
        display_map[foreground_mask] = (
            1 + np.round(normalized[foreground_mask] * 254.0)
        ).astype(np.uint8)
        return display_map

    @staticmethod
    def _score_from_map(raw_map, foreground_mask=None):
        """Average the highest-scoring 5% of foreground locations."""

        if foreground_mask is not None and foreground_mask.shape == raw_map.shape:
            flattened = raw_map[foreground_mask]
        else:
            flattened = raw_map.reshape(-1)
        top_count = max(
            1, int(np.ceil(flattened.size * 0.05))
        )

        top_values = np.partition(
            flattened, flattened.size - top_count
        )[-top_count:]

        return float(np.mean(top_values))

    def get_anomaly_map(self, image):
        """
        Return a uint8 grayscale heatmap.

        Brighter areas indicate larger feature differences, not
        necessarily confirmed physical defects.
        """

        raw_map = self._calculate_map(image)
        display_map = self._to_display_map(raw_map, self.last_foreground_mask)

        self.last_map = display_map
        return display_map

    def score_image(self, image):
        """Return an image-level anomaly score, not a probability."""

        raw_map = self._calculate_map(image)
        score = self._score_from_map(raw_map, self.last_foreground_mask)

        self.last_score = score
        return score

    def predict_image(self, image):
        """
        Return the score and map in the format expected by app.py.
        """

        raw_map = self._calculate_map(image)
        score = self._score_from_map(raw_map, self.last_foreground_mask)
        display_map = self._to_display_map(raw_map, self.last_foreground_mask)

        self.last_score = score
        self.last_map = display_map

        return {
            "anomaly_score": score,
            "anomaly_map": display_map,
            "is_fitted": self.is_fitted,
        }

    # Compatibility aliases for other existing project code.
    def predict(self, image):
        return self.predict_image(image)

    def score(self, image):
        return self.score_image(image)

    def anomaly_map(self, image):
        return self.get_anomaly_map(image)
