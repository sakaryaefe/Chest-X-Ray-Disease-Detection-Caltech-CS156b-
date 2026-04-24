#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH -p gpu
#SBATCH -J "resnet50_peakyblinders"
#SBATCH --output=/resnick/groups/CS156b/from_central/2026/peakyblinders/logs/resnet_%j.log
#SBATCH --error=/resnick/groups/CS156b/from_central/2026/peakyblinders/logs/resnet_%j.err
#SBATCH --mail-user=rotieno@caltech.edu
#SBATCH --mail-type=BEGIN,END,FAIL

mkdir -p /resnick/groups/CS156b/from_central/2026/peakyblinders/logs
cd /resnick/groups/CS156b/from_central/2026/peakyblinders
source /resnick/groups/CS156b/from_central/2026/peakyblinders/.venv/bin/activate

python -u ResNet.py