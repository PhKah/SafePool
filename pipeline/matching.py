"""One-to-one matching and diagnostics for unmatched SafePool boxes."""

import numpy as np

from src.metrics import CLASS_NAMES, DROWNING_CLASS, NUM_CLASSES, box_iou_xyxy, safe_div


UNMATCHED = NUM_CLASSES
RELAXED_IOU = 0.25
CROWDED_MIN_PEOPLE = 3


def image_geometry(predictions, ground_truth):
    labels = np.array([row[0] for row in ground_truth], dtype=np.int64)
    if np.any((labels < 0) | (labels >= NUM_CLASSES)):
        raise ValueError("A ground-truth label is outside the behavior classes")
    boxes = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
             for _, cx, cy, w, h in ground_truth]
    return box_iou_xyxy(predictions.boxes, boxes), labels


def greedy_matches(ious, scores, threshold):
    matches = np.full(ious.shape[0], -1, dtype=np.int64)
    available = np.ones(ious.shape[1], dtype=bool)
    for index in np.argsort(-scores, kind="stable"):
        if not available.any():
            break
        eligible = np.where(available, ious[index], -1.0)
        match = int(eligible.argmax())
        if eligible[match] >= threshold:
            matches[index] = match
            available[match] = False
    return matches


def optimal_matches(ious, threshold):
    """Maximize number of eligible pairs first, then their total IoU."""
    from scipy.optimize import linear_sum_assignment

    matches = np.full(ious.shape[0], -1, dtype=np.int64)
    if not ious.size:
        return matches
    valid = ious >= threshold
    bonus = min(ious.shape) + 1
    weights = np.where(valid, bonus + ious, 0.0)
    row, col = linear_sum_assignment(weights, maximize=True)
    keep = valid[row, col]
    matches[row[keep]] = col[keep]
    return matches


def confusion_from_matches(matches, labels, gt_labels):
    counts = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
    paired = matches >= 0
    matched_gt = matches[paired]
    np.add.at(counts, (gt_labels[matched_gt], labels[paired]), 1)
    np.add.at(counts[UNMATCHED], labels[~paired], 1)
    missed_gt = np.ones(len(gt_labels), dtype=bool)
    missed_gt[matched_gt] = False
    np.add.at(counts[:, UNMATCHED], gt_labels[missed_gt], 1)
    return counts


def matching_summary(matrix):
    support = matrix[:NUM_CLASSES].sum(axis=1)
    paired = matrix[:NUM_CLASSES, :NUM_CLASSES].sum(axis=1)
    return {
        "people": int(support.sum()),
        "matched_people": int(paired.sum()),
        "person_recall": safe_div(paired.sum(), support.sum()),
        "drowning_located": int(paired[DROWNING_CLASS]),
        "drowning_support": int(support[DROWNING_CLASS]),
        "drowning_localization_recall": safe_div(paired[DROWNING_CLASS], support[DROWNING_CLASS]),
        "drowning_correct_class_and_box": int(matrix[DROWNING_CLASS, DROWNING_CLASS]),
        "drowning_e2e_recall": safe_div(matrix[DROWNING_CLASS, DROWNING_CLASS], support[DROWNING_CLASS]),
    }


class BoxDiagnostics:
    def __init__(self, threshold):
        self.threshold = threshold
        self.confusions = np.zeros((2, 3, NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
        self.unmatched_predictions = np.zeros((NUM_CLASSES, 3), dtype=np.int64)
        self.missed_ground_truth = np.zeros((NUM_CLASSES, 3), dtype=np.int64)
        self.near_misses_with_correct_class = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.crowded_images = 0
        self.images_with_more_optimal_matches = 0
        self.crowded_images_with_more_optimal_matches = 0
        self.low_overlap_examples = []

    def update(self, predictions, ground_truth, image_path):
        ious, gt_labels = image_geometry(predictions, ground_truth)
        labels = predictions.labels
        greedy = greedy_matches(ious, predictions.person_scores, self.threshold)
        optimal = optimal_matches(ious, self.threshold)
        relaxed = greedy_matches(ious, predictions.person_scores, RELAXED_IOU)
        matrices = np.stack([confusion_from_matches(matches, labels, gt_labels)
                             for matches in (greedy, optimal, relaxed)])
        crowded = len(gt_labels) >= CROWDED_MIN_PEOPLE
        self.confusions[0] += matrices
        if crowded:
            self.confusions[1] += matrices
            self.crowded_images += 1
        if np.count_nonzero(optimal >= 0) > np.count_nonzero(greedy >= 0):
            self.images_with_more_optimal_matches += 1
            self.crowded_images_with_more_optimal_matches += int(crowded)

        best_for_pred = ious.max(axis=1, initial=0.0)
        best_for_gt = ious.max(axis=0, initial=0.0)
        unmatched = greedy < 0
        missed = np.ones(len(gt_labels), dtype=bool)
        missed[greedy[~unmatched]] = False
        for column, (low, high) in enumerate(((self.threshold, np.inf), (RELAXED_IOU, self.threshold),
                                              (0.0, RELAXED_IOU))):
            pred_mask = unmatched & (best_for_pred >= low) & (best_for_pred < high)
            gt_mask = missed & (best_for_gt >= low) & (best_for_gt < high)
            np.add.at(self.unmatched_predictions[:, column], labels[pred_mask], 1)
            np.add.at(self.missed_ground_truth[:, column], gt_labels[gt_mask], 1)
            if column == 1 and gt_mask.any():
                near_gt = gt_labels[gt_mask]
                same_class_near = ((ious[:, gt_mask] >= RELAXED_IOU)
                                   & (labels[:, None] == near_gt)).any(axis=0)
                np.add.at(self.near_misses_with_correct_class, near_gt[same_class_near], 1)

        for index in np.flatnonzero(unmatched & (labels == DROWNING_CLASS) & (best_for_pred < RELAXED_IOU)):
            self.low_overlap_examples.append({
                "image": image_path,
                "box_xyxy": predictions.boxes[index].tolist(),
                "best_iou": float(best_for_pred[index]),
                "drowning_probability": float(predictions.probabilities[index, DROWNING_CLASS]),
            })
        self.low_overlap_examples.sort(
            key=lambda sample: sample["drowning_probability"], reverse=True,
        )
        del self.low_overlap_examples[12:]
        return matrices[0]

    def report(self):
        methods = ("greedy_main_iou", "optimal_main_iou", "greedy_relaxed_iou")
        return {
            "main_iou": self.threshold,
            "relaxed_iou": RELAXED_IOU,
            "crowded_min_people": CROWDED_MIN_PEOPLE,
            "crowded_images": self.crowded_images,
            "images_with_more_optimal_matches": self.images_with_more_optimal_matches,
            "crowded_images_with_more_optimal_matches": self.crowded_images_with_more_optimal_matches,
            "matching_comparison": {
                scope: {method: matching_summary(matrix) for method, matrix in zip(methods, matrices)}
                for scope, matrices in zip(("all", "crowded"), self.confusions)
            },
            "unmatched_predictions_by_predicted_class": {
                name: dict(zip(("duplicate_geometry", "near_box", "low_overlap"),
                               self.unmatched_predictions[i].tolist()))
                for i, name in CLASS_NAMES.items()
            },
            "missed_ground_truth_by_true_class": {
                name: {
                    **dict(zip(("eligible_box_taken", "near_box", "low_overlap"),
                               self.missed_ground_truth[i].tolist())),
                    "near_box_with_correct_behavior": int(self.near_misses_with_correct_class[i]),
                }
                for i, name in CLASS_NAMES.items()
            },
            "high_confidence_low_overlap_drowning_examples": self.low_overlap_examples,
        }
