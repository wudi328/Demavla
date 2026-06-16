# DeMaVLA

DeMaVLA is a Vision-Language-Action (VLA) foundation model for real-world deformable object manipulation.

Paper: https://arxiv.org/pdf/2605.31286  
Model: https://huggingface.co/Midea-AIRC/DeMaVLA  

---

## Data

The dataset follows the LeRobot v3 format. Users should modify dataset paths in YAML files under the `yaml/` directory.

---

## Training

Training is launched using the training pipeline script:

bash scripts/aloha/train_DeMaVLA_robotwin_stage2.sh

---

## Citation

@article{demavla2026,
  title={DeMaVLA: A Vision-Language-Action Foundation Model for Deformable Manipulation},
  year={2026},
  url={https://arxiv.org/pdf/2605.31286}
}
