def mean_squared_error(y_actual, y_predicted):
    squared_error = (y_predicted - y_actual) ** 2
    return squared_error.sum() / len(y_actual)
