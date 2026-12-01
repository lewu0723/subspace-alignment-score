import sys
import torch
import pandas as pd

sys.path.insert(0, sys.path[0]+"/../")
from lib.utils import get_principal_components, get_principal_angles

def main(argv):
    model_name = argv[0]

    subjects = ["cs", "eess", "math", "physics", "q-bio", "stat"]
    titles = ["CS", "EESS", "Mathematics", "Physics", "QB", "Statistics"]

    rs_output_list_0 = []
    rs_output_list_1 = []
    for subject in subjects:
        rs_output_list_0.append(torch.load(f"scores/{model_name}/rs_outputs_{subject}_0.pth", weights_only=True))
        rs_output_list_1.append(torch.load(f"scores/{model_name}/rs_outputs_{subject}_1.pth", weights_only=True))
    
    layer_num = len(rs_output_list_0[0])

    for layer_i in range(layer_num):
        df = pd.DataFrame(index=titles, columns=titles)

        for i in range(len(subjects)):
            rs_outputs_i = rs_output_list_0[i][layer_i]
            principal_components_i = get_principal_components(rs_outputs_i)
            
            for j in range(i, len(subjects)):
                if i == j:
                    rs_outputs_j = rs_output_list_1[j][layer_i]
                else:
                    rs_outputs_j = rs_output_list_0[j][layer_i]
                principal_components_j = get_principal_components(rs_outputs_j)

                _, cosines = get_principal_angles(principal_components_i, principal_components_j)
                df.iloc[i, j] = round(cosines.mean().item(), 4)

        df.to_csv(f"results/{model_name}/mpas_domain/similarity_layer_{layer_i}.csv")

if __name__ == "__main__":
    main(sys.argv[1:])
