# Sidewalk Encroachment Detection Using Deep Learning

A deep learning project for detecting sidewalk encroachments (illegal parking, stalls, and obstructions) to enhance urban accessibility.

## Dataset

This project uses the **FootpathVision** dataset, which is specifically designed for detecting sidewalk encroachment in dense urban environments. The dataset comprises 1,238 images collected from Dhaka, Bangladesh.

**Dataset Information:**
- **Source**: [Mendeley Data Repository](https://data.mendeley.com/datasets/szkhrh8dc8/1)
- **License**: CC BY 4.0
- **Classes**: Encroached footpaths and Clear footpaths
- **Encroachment Types**: Illegal stalls (vendor structures, pushcarts, makeshift shops, furniture) and illegal parking

**Download the Dataset:**
1. Visit: https://data.mendeley.com/datasets/szkhrh8dc8/1
2. Click "Download All" to get the complete dataset
3. Extract the downloaded files to your working directory

**Important**: After downloading the dataset, you can access it using your preferred method:
- **Google Drive**: Upload to Drive and mount in Colab (as shown in Experiment 1)
- **Local Storage**: Use local file paths (update paths in notebooks)
- **Roboflow**: Upload to Roboflow and use their API (as shown in Experiments 2 and 3)
- **Other Cloud Storage**: Adapt the code to use your preferred cloud storage service

**Note**: The notebooks show example implementations using Google Drive and Roboflow. You should replace these with your own dataset paths and access methods after downloading the dataset.

## Project Structure

```
PaperML/
├── Footpath.ipynb              # Experiment 1: Binary Classification without Annotations
├── Binary_detection.ipynb      # Experiment 2: Binary Classification with COCO Annotations
├── research_footpath.ipynb     # Experiment 3: Multi-Class Classification with COCO Annotations
├── Yolov8.ipynb               # Experiment 4: YOLOv8 Object Detection with COCO Annotations
└── README.md                   
```

## Experiments Overview

This project contains four distinct experiments, each using different approaches and annotation formats:

1. **Footpath.ipynb**: Binary classification using images without annotations (example: Google Drive)
2. **Binary_detection.ipynb**: Binary classification using COCO-annotated images (example: Roboflow)
3. **research_footpath.ipynb**: Multi-class classification using COCO-annotated images (example: Roboflow)
4. **Yolov8.ipynb**: YOLOv8 object detection for encroachment localization using COCO-annotated images (example: Roboflow)

**Note**: The data sources shown (Google Drive, Roboflow) are examples. After downloading the dataset from Mendeley, you can use any access method you prefer by updating the paths in the notebooks.

---

## Prerequisites

### Required Software
- Python 3.7 or higher
- Google Colab account (recommended) OR local environment with GPU support
- Access to the FootpathVision dataset (download from Mendeley)

### Required Python Packages
```bash
pip install tensorflow keras numpy opencv-python matplotlib seaborn scikit-learn roboflow Pillow tqdm
```

**Additional packages for Experiment 4 (YOLOv8):**
```bash
pip install ultralytics torch torchvision pandas PyYAML
```

---

## How to Run the Project

### Option 1: Using Google Colab (Recommended)

1. **Open Google Colab**
   - Go to https://colab.research.google.com/
   - Sign in with your Google account

2. **Upload Notebook**
   - Click "File" → "Upload notebook"
   - Select one of the `.ipynb` files from this project
   - OR use "File" → "New notebook" and copy code cells

3. **Enable GPU** (Important for training)
   - Click "Runtime" → "Change runtime type"
   - Select "GPU" as Hardware accelerator
   - Click "Save"

4. **Download and Prepare Dataset**
   - Download the FootpathVision dataset from Mendeley
   - Choose your preferred access method (see experiment-specific instructions)
   - Update dataset paths in the notebook accordingly

5. **Follow experiment-specific instructions below**

### Option 2: Using Local Environment

1. **Install Dependencies**
   ```bash
   pip install tensorflow keras numpy opencv-python matplotlib seaborn scikit-learn roboflow Pillow tqdm
   ```

2. **Download and Prepare Dataset**
   - Download the FootpathVision dataset from Mendeley
   - Extract to a local directory
   - Update all file paths in the notebooks to point to your local dataset location

3. **Update File Paths**
   - Replace Google Drive paths (`/content/drive/MyDrive/...`) with local paths
   - Replace Colab-specific imports (e.g., `from google.colab import files`) with local alternatives
   - Update Roboflow API calls if using local dataset instead

4. **Run Jupyter Notebook**
   ```bash
   jupyter notebook
   ```
   - Open the desired `.ipynb` file
   - Run cells sequentially

---

## Experiment 1: Footpath.ipynb

**Type**: Binary Classification without Annotations  
**Data Source Example**: Google Drive (you can use any storage method)  
**Purpose**: Classify footpaths as encroached or non-encroached using images without bounding box annotations

### Step-by-Step Execution

#### Download and Prepare Dataset
1. **Download FootpathVision dataset** from Mendeley:
   - Visit: https://data.mendeley.com/datasets/szkhrh8dc8/1
   - Download and extract the dataset

2. **Choose Your Access Method**:
   
   **Option A: Google Drive (Example shown in notebook)**
   - Organize dataset structure:
     ```
     enhanced_footpath/
     ├── encroached/
     │   └── [all encroached images]
     └── non_encroached/
         └── [all non-encroached images]
     ```
   - Upload this folder to your Google Drive
   - Update path in Cell 2 to match your Drive location
   
   **Option B: Local Storage**
   - Organize dataset in the same folder structure locally
   - Update paths in Cell 2 to your local directory (e.g., `C:/datasets/enhanced_footpath`)
   
   **Option C: Other Cloud Storage**
   - Adapt the code to mount/access your preferred cloud storage
   - Update paths accordingly

#### Setup and Configure Paths
- **Cell 0**: Run to import all required libraries
- **Cell 1**: Mount Google Drive (if using Option A)
  - Click the authorization link when prompted
  - Copy and paste the authorization code
  - **If using local storage**: Skip this cell or modify to access your local dataset



### Important Notes for Experiment 1
- **Dataset location**: Update all paths in the notebook to match your chosen access method
- **Folder structure**: Ensure two subfolders: `encroached/` and `non_encroached/`
- **No annotations needed**: This experiment uses full images, not cropped regions
- **Path customization**: All paths shown are examples - replace with your actual dataset paths

---

## Experiment 2: Binary_detection.ipynb

**Type**: Binary Classification with COCO Annotations  
**Data Source Example**: Roboflow (you can use any storage method)  
**Purpose**: Compare multiple deep learning architectures using COCO-format annotated images


#### Download Dataset (If using Roboflow)
- **Cell 0**: Install Roboflow and download dataset
  - **Update required**: Replace `api_key_here`, `workspace_name`, and `project_name` with your own
  - **What it does**: Downloads COCO-format dataset from Roboflow
  - **Output**: Creates dataset directory with train/test/valid splits
  - **If using local dataset**: Skip this cell and update paths in subsequent cells

### Important Notes for Experiment 2
- **Dataset access**: Update all paths to match your chosen access method
- **Roboflow setup**: If using Roboflow, update API key, workspace, and project names in Cell 0
- **Local dataset**: If using local dataset, ensure COCO format annotations are present
- **COCO format**: Uses bounding box annotations to extract patches

---

## Experiment 3: research_footpath.ipynb

**Type**: Multi-Class Classification with COCO Annotations  
**Data Source Example**: Roboflow (you can use any storage method)  
**Purpose**: Distinguish between illegal-stalls and illegal-parkings using COCO-annotated images

### Important Notes for Experiment 3
- **Dataset access**: Update all paths to match your chosen access method
- **Roboflow setup**: If using Roboflow, update API key, workspace, and project names in Cell 3
- **Local dataset**: If using local dataset, ensure COCO format annotations are present
- **Class imbalance**: Dataset may be imbalanced - notebook automatically balances through augmentation
- **COCO format**: Uses bounding box annotations to crop specific regions
- **Path customization**: All paths shown are examples - replace with your actual dataset paths

---

## Experiment 4: Yolov8.ipynb

**Type**: Object Detection with COCO Annotations  
**Data Source Example**: Roboflow (you can use any storage method)  
**Purpose**: Train YOLOv8 model for object detection to localize encroachments in images using bounding boxes

### Important Notes for Experiment 4
- **Dataset access**: Update all paths to match your chosen access method
- **Roboflow setup**: If using Roboflow, update API key, workspace, and project names in Cell 0
- **Local dataset**: If using local dataset, ensure COCO format annotations are present
- **YOLO format**: Converts COCO annotations to YOLO format (normalized bounding boxes)
- **Model**: Uses YOLOv8s (small variant, ~11M parameters) for good balance of speed and accuracy
- **Training**: 100 epochs with optimized hyperparameters, early stopping enabled
- **Path customization**: All paths shown are examples - replace with your actual dataset paths

---

## Common Issues and Solutions

### Issue 1: "FileNotFoundError" or "Directory not found"
**Solution**: 
- Check that dataset paths are correct and updated to match your access method
- For Colab: Ensure Google Drive is mounted (if using Drive)
- For local: Update all paths to match your local directory structure
- Verify dataset folders exist and contain images
- Ensure you've downloaded the dataset from Mendeley first

### Issue 2: "Out of memory" error
**Solutions**:
- Reduce `batch_size` from 32 to 16 or 8
- Use smaller image size (e.g., 128x128 instead of 224x224)
- Close other applications to free up memory
- Use Google Colab Pro for more RAM

### Issue 3: "ModuleNotFoundError"
**Solution**:
```bash
pip install [missing_module_name]
```
Or install all requirements:
```bash
pip install tensorflow keras numpy opencv-python matplotlib seaborn scikit-learn roboflow Pillow tqdm
```
For YOLOv8 (Experiment 4):
```bash
pip install ultralytics torch torchvision pandas PyYAML
```

### Issue 4: Roboflow API key error
**Solution**:
- Sign up at https://roboflow.com/
- Get your API key from account settings
- Replace `api_key_here` in the notebook cells with your actual API key
- **Note**: If using local dataset, you don't need Roboflow - skip those cells

### Issue 5: Training takes too long
**Solutions**:
- Ensure GPU is enabled in Colab: Runtime → Change runtime type → GPU
- Reduce number of epochs
- Use smaller models (MobileNetV2 instead of ResNet50, YOLOv8n instead of YOLOv8s)
- Reduce image size
- For YOLOv8: Reduce batch size or use smaller model variant (yolov8n.pt)

### Issue 6: Model files not saving
**Solution**:
- In Colab: Download models before disconnecting (runtime is temporary)
- Or save to Google Drive instead of local Colab storage
- Update save paths to your preferred location

### Issue 7: Google Drive mount issues
**Solution**:
- Ensure you're signed into the correct Google account
- Check that authorization code is copied correctly
- Try remounting if connection is lost
- Verify folder paths match your Drive structure
- **Alternative**: Use local storage instead of Drive

### Issue 8: Dataset paths not working
**Solution**:
- Verify you've downloaded the dataset from Mendeley
- Check that paths in notebooks match your actual dataset location
- For Windows: Use forward slashes or raw strings (e.g., `r"C:\datasets\..."`)
- For Linux/Mac: Use absolute paths starting with `/`
- Ensure folder structure matches what the notebook expects

### Issue 9: YOLOv8 import or CUDA errors
**Solution**:
- Install PyTorch with CUDA support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Verify GPU is available: Run `import torch; print(torch.cuda.is_available())`
- Reinstall ultralytics: `pip install --upgrade ultralytics`
- For CPU-only training: Model will be slower but should work

---

## Next Steps After Training

1. **Download Models**: Save trained models to your local machine or preferred storage
2. **Test on New Images**: Use the prediction cells to test on new data
3. **Fine-tune**: Adjust hyperparameters if needed
4. **Deploy**: Integrate models into applications or APIs

---

## Getting Help

If you encounter issues:
1. Check the "Common Issues" section above
2. Verify all file paths are correct and updated to match your access method
3. Ensure all dependencies are installed
4. Check that datasets are properly downloaded from Mendeley and organized
5. Review error messages carefully - they often indicate the specific problem
6. Verify API keys are correct (only if using Roboflow)
7. Ensure dataset structure matches the expected format

---

## Notes

- **Google Colab**: Free tier has usage limits. Consider Colab Pro for longer training sessions
- **GPU**: Essential for training. Enable in Colab: Runtime → Change runtime type → GPU
- **Data Storage**: Colab runtime is temporary. Save important files to Drive or download them
- **API Keys**: Keep Roboflow API keys secure and don't share them publicly
- **Dataset Citation**: When using the FootpathVision dataset, please cite the original research paper
- **Path Customization**: All paths in the notebooks are examples. You must update them to match your dataset location and preferred access method
- **Dataset Access**: The notebooks show examples using Google Drive and Roboflow, but you can use any storage method by updating the paths accordingly

---

## Dataset Citation

If you use the FootpathVision dataset, please cite:

```
FootpathVision Dataset
DOI: 10.17632/szkhrh8dc8.1
Available at: https://data.mendeley.com/datasets/szkhrh8dc8/1
```
