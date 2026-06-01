from scipy.stats import wilcoxon


def wilcoxon_test(
    scores_model1,
    scores_model2
):

    statistic, p_value = wilcoxon(
        scores_model1,
        scores_model2
    )

    return statistic, p_value