
import sys
import pickle
import traceback
from pathlib import Path

PROJECT_ROOT = Path('C:\\Users\\u2470130\\OneDrive\\research\\onlinecaus\\implementation\\CliquePicking\\cliquepicking_python')
sys.path.insert(0, str(PROJECT_ROOT))

from observational_cpdag_gaussian import make_observationally_estimated_cpdag_problem

input_pickle = Path('C:\\Users\\u2470130\\OneDrive\\research\\onlinecaus\\implementation\\CliquePicking\\cliquepicking_python\\multi_seed_results_notebook\\cpdag_timeout_tmp\\seed_118_oracle_problem.pkl')
output_pickle = Path('C:\\Users\\u2470130\\OneDrive\\research\\onlinecaus\\implementation\\CliquePicking\\cliquepicking_python\\multi_seed_results_notebook\\cpdag_timeout_tmp\\seed_118_estimated_problem.pkl')
error_txt = Path('C:\\Users\\u2470130\\OneDrive\\research\\onlinecaus\\implementation\\CliquePicking\\cliquepicking_python\\multi_seed_results_notebook\\cpdag_timeout_tmp\\seed_118_error.txt')

try:
    with open(input_pickle, "rb") as f:
        problem_oracle = pickle.load(f)

    result = make_observationally_estimated_cpdag_problem(
        problem=problem_oracle,
        candidate_max_indegree=5,
        ridge_lambda=1e-06,
        min_sigma2=1e-06,
        gies_debug=0,
        validate_sampler=True,
    )

    with open(output_pickle, "wb") as f:
        pickle.dump(result, f)

except BaseException:
    error_txt.write_text(traceback.format_exc())
    raise
