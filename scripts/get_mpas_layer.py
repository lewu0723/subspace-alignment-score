import sys
import torch
import pandas as pd

sys.path.insert(0, sys.path[0]+"/../")
from lib.utils import get_principal_components, get_principal_angles

def main(argv):
    model_name = argv[0]

    subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]
    titles = ["CS", "EESS", "Mathematics", "Physics", "QB", "Statistics"]

    for i in range(len(subjects)):
        rs_outputs_list = torch.load(f"scores/{model_name}/rs_outputs_{subjects[i]}_0.pth", weights_only=True)
        layer_num = len(rs_outputs_list)

        principal_components_list = []
        for layer_i in range(layer_num):
            principal_components_list.append(get_principal_components(rs_outputs_list[layer_i]))

        df = pd.DataFrame(index=range(layer_num), columns=range(layer_num))
        
        for layer_i in range(layer_num):
            for layer_j in range(layer_i, layer_num):
                _, cosines = get_principal_angles(principal_components_list[layer_i], principal_components_list[layer_j])
                df.iloc[layer_i, layer_j] = round(cosines.mean().item(), 4)

        df.to_csv(f"results/{model_name}/mpas_layer/similarity_{titles[i]}.csv")

if __name__ == "__main__":
    main(sys.argv[1:])
