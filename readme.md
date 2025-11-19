
# SMART Shopper - NER for Smarter Grocery Insights


-- To Be Filled --

## Installation

Software requirements:

[Anaconda Navigator](https://www.anaconda.com/download)

**Instructions:**

- Install Anaconda Navigator.
- Clone the Repository.
    ```bash
    git clone https://github.com/raaja-snd/SmartShopper.git
    ```
- Create a new environment using Anaconda Prompt with the specified Python version.
    ```bash
    conda create -n example_env python=3.12
    ```
  (Note: Please choose the name of your choice in place of 'example_env') 
- Activate the new environment.
    ```bash
    conda activate example_env
    ```
- From Anaconda Prompt navigate to the path with **requirements.txt** file in your cloned repository.
- Install the packages required using the following command.
    ```bash
    pip install -r requirements.txt
    ```
- The model is stored in S3 for Data versioning using DVC. The DVC should be given access to pull the model for using it.
    Use the following commands from Anaconda prompt. Access Key and Secret access key will be provided upon request.
    ```bash
    dvc remote modify --local dl_dsti access_key_id 'Key to be given'
    dvc remote modify --local dl_dsti secret_access_key 'Key to be given'
    ```
- Run the following command to pull the model from s3 bucket.
    ```bash
    dvc pull
    ```
- To run the web application, navigate to the project root directory where you can find **app.py** file and run the following command.
    ```bash
    streamlit run app.py
    ```

## Usage:

### Step 1:
- Enter the Desiered text in the text box and click on Run NER.

    <img src="img/1.png" alt="Step 1" width="500">

### Step 2:
- The model runs and tags the words specific to Grocery, Food and world cusine.

    <img src="img/2.png" alt="Step 2" width="500">

### Step 3:
- A separate section for the words being identified by the model.

    <img src="img/3.png" alt="Step 3" width="500">
    
## Authors

- [Andrei Roumiantsev](https://github.com/AndreiRRR)
- [Yulia Chernova](https://github.com/yuliachern)
- [Anna Khisamutdinova](https://github.com/AnnaKhisamutdinova)
- [Joel Bolduc](https://github.com/joelbolduc)
- [Raaja Selvanaathan Datchanamourthy](https://github.com/raaja-snd)