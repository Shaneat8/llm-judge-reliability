def calculate_accuracy(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    if not y_true:
        raise ValueError("Inputs must not be empty")

    correct = sum(
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    )

    return correct / len(y_true)


def calculate_confusion_matrix(y_true, y_pred, labels):
    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    matrix = [
        [0 for _ in labels]
        for _ in labels
    ]

    label_to_index = {
        label: index
        for index, label in enumerate(labels)
    }

    for actual, predicted in zip(y_true, y_pred):
        if actual not in label_to_index:
            raise ValueError(f"Unknown actual label: {actual}")

        if predicted not in label_to_index:
            raise ValueError(f"Unknown predicted label: {predicted}")

        matrix[label_to_index[actual]][
            label_to_index[predicted]
        ] += 1

    return matrix


def calculate_mae(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    if not y_true:
        raise ValueError("Inputs must not be empty")

    return sum(
        abs(actual - predicted)
        for actual, predicted in zip(y_true, y_pred)
    ) / len(y_true)


def test_accuracy():
    assert calculate_accuracy(
        [1, 0, 1, 0],
        [1, 0, 0, 0],
    ) == 0.75


def test_confusion_matrix():
    result = calculate_confusion_matrix(
        ["incorrect", "correct", "correct"],
        ["incorrect", "incorrect", "correct"],
        ["incorrect", "correct"],
    )

    assert result == [
        [1, 0],
        [1, 1],
    ]


def test_quality_mae():
    result = calculate_mae(
        [5, 4, 3],
        [4, 4, 1],
    )

    assert abs(result - 1.0) < 1e-9


def test_accuracy_rejects_mismatched_lengths():
    try:
        calculate_accuracy([1, 0], [1])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_mae_rejects_empty_inputs():
    try:
        calculate_mae([], [])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
