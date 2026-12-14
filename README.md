# NeSyAI4Cyber

Neuro-symbolic AI for network intrusion detection, with a focus on detecting **previously unseen (zero-day) attacks**.
This repository contains the code behind the cybersecurity part of the PhD thesis
[*Neuro-Symbolic Integration and Its Applications*](https://iris.polito.it/retrieve/24697c92-772b-4a4e-8274-8673c4b63e38/II_conv_Thesis_BIZZARRI.pdf)
(A. Bizzarri, Politecnico di Torino, 2025; chapters 12 and 17).

## Repository structure

### `LTN-Based`
Hybrid Logic Tensor Network (Hybrid-LTN): a 1D CNN trained on packet payloads with a hybrid loss that combines
cross-entropy with the satisfiability of logical axioms separating benign from malicious traffic.
The logic acts as a regulariser and improves the detection of unknown attacks.

### `CyberDS`
Dataset preparation. A modified version of the Payload-Byte tool,
extended to also support the ACI-IoT-2023 dataset and to add a `unique_id` column shared by the payload and
NetFlow `.csv` files, so that the two views of the same traffic can be linked.

### `DEC-DT`
TEX-DEC (Tree EXtreme gradient boosting with Deep Embedded Clustering), the name used in the AIxIA 2024 paper and in the thesis.
A supervised Deep Embedded Clustering model, trained with KL-divergence, a centroid-based contrastive loss and a
classification loss, learns a latent space in which a tree-based classifier separates known traffic from novel attacks
(open-set recognition).

## Datasets

The experiments use public datasets, which are not redistributed here:

- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- [ACI-IoT-2023](https://www.kaggle.com/datasets/emilynack/aci-iot-network-traffic-dataset-2023)

## Citations

If you use this code, please cite:

- Bizzarri, A., Yu, C.-E., Jalaian, B., Riguzzi, F., & Bastian, N. D. (2025). Neuro-symbolic integration for open set recognition in network intrusion detection. In *AIxIA 2024 – Advances in Artificial Intelligence*, Lecture Notes in Computer Science. Springer. **Best Student Paper Award.** [Springer link](https://link.springer.com/chapter/10.1007/978-3-031-80607-0_5)
- [Bizzarri, A., Jalaian, B., Riguzzi, F., & Bastian, N. D. (2024). A neuro-symbolic artificial intelligence network intrusion detection system. In *2024 33rd International Conference on Computer Communications and Networks (ICCCN)* (pp. 1–9). IEEE.](https://ieeexplore.ieee.org/abstract/document/10637618)
- [Bizzarri, A., Yu, C.-E. J., Jalaian, B., Riguzzi, F., & Bastian, N. D. (2025). Neurosymbolic AI for network intrusion detection systems: A survey. *Journal of Information Security and Applications*, 94, 104205.](https://www.sciencedirect.com/science/article/pii/S221421262500242X)
- [Bizzarri, A., Yu, C.-E., Jalaian, B., Riguzzi, F., & Bastian, N. D. (2024). A synergistic approach in network intrusion detection by neurosymbolic AI. arXiv:2406.00938.](https://arxiv.org/abs/2406.00938)

## Acknowledgements

This work was carried out at the University of Ferrara and during a research visit at the Institute for Human and
Machine Cognition (IHMC) and the University of West Florida. It was partly supported by the U.S. Military Academy
(cooperative agreement W911NF-23-2-0108), the U.S. Army DEVCOM Army Research Laboratory (USMA 21050) and DARPA (USMA 23004).

## License

This code is released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You are free to use, share and adapt it, provided that you give appropriate credit by citing the publications listed
in the [Citations](#citations) section.
