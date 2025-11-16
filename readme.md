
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
    dvc remote modify --local model_storage access_key_id 'Key to be given'
    dvc remote modify --local model_storage secret_access_key 'Key to be given'
    ```
  (Note: Please choose the name of your choice in place of 'model_storage')
- Run the following command to pull the model from s3 bucket.
    ```bash
    dvc pull
    ```
    
## Authors

- [Andrei Roumiantsev](https://github.com/AndreiRRR)
- [Yulia Chernova](https://github.com/yuliachern)
- [Anna Khisamutdinova](https://github.com/AnnaKhisamutdinova)
- [Joel Bolduc](https://github.com/joelbolduc)
- [Raaja Selvanaathan Datchanamourthy](https://github.com/raaja-snd)