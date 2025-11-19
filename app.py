##############################################################################
#
# Web Application : NER Grocery
#                   DSTI, Deep Learning Project, October 2025
#
#                   The app performs groceries classification using
#                   pretrained DL model. 
#
##############################################################################

import streamlit as st
import pandas as pd
import json
from transformers import AutoModelForTokenClassification, AutoTokenizer
import torch

# --- Configuration ---
MODEL_PATH = "./models/ner_deberta_model"
# ---


# Define a color scheme for your common NER labels
LABEL_COLORS = {
    "LABEL_0":  "#FF0000", # Alcoholic drinks : red
    "LABEL_1":  "#D327F5", # Baking, Cooking : Light blue
    "LABEL_2":  "#800000", # Breads : Marron
    "LABEL_3":  "#FFD700", # Cereals, Grains : Gold 
    "LABEL_4":  "#FF1493", # Dietary Restrictions, Health, Allergens : Lemon
    "LABEL_5":  "#ADD8E6", # Frozen Desserts : Light blue
    "LABEL_6":  "#87CEEB", # PREPARED MEAL : Moccasin
    "LABEL_7":  "#006400", # FRUITS & VEGETABLES : Light Green
    "LABEL_8":  "#FFFF00", # Grains, Cereal : Yellow    
    "LABEL_9":  "#8B4513", # Hot Drinks, Chilled Drinks : Saddle Brown
    "LABEL_10": "#0000FF", # Lactose, Diary, Eggs, Cheese, Yoghurt : Blue
    "LABEL_11": "#D2691E", # Meal Kits' : Chocolate
    "LABEL_12": "#800080", # MEAT, FISH, SEAFOOD : Cayn
    "LABEL_13": "#4B0082", # Rice Pasta and Pulses
    "LABEL_14": "#B8860B", # Snacks, Pastries, Treats, Deserts, Chocolate
    "LABEL_15": "#FFA500", # SPICIES : Orange
    "LABEL_16": "#FF00FF", # WORLD CUISINE : Fuchsia
    "LABEL_17": "#FF0000", # Alcoholic drinks
    "LABEL_18": "#D327F5", # Baking, Cooking
    "LABEL_19": "#800000", # Breads
    "LABEL_20": "#FFD700", # Cereals, Grains 
    "LABEL_21": "#FF1493", # Dietary Restrictions, Health, Allergens
    "LABEL_22": "#ADD8E6", # Frozen Desserts
    "LABEL_23": "#87CEEB", # Prepared Meals
    "LABEL_24": "#006400", # FRUITS & VEGETABLES
    "LABEL_25": "#FFFF00", # Grains, Cereal
    "LABEL_26": "#8B4513", # Hot Drinks, Chilled Drinks 
    "LABEL_27": "#0000FF", # Lactose, Diary, Eggs, Cheese, Yoghurt
    "LABEL_28": "#D2691E", # Meal Kits
    "LABEL_29": "#800080", # MEAT, FISH, SEAFOOD
    "LABEL_30": "#B8860B", # Snacks, Pastries, Treats
    "LABEL_31": "#FFA500", # Spices, Sauces
    "LABEL_32": "#4B0082", #
    "LABEL_33": ""         # No color for Outside
}

# Define NER labels and categories
# Define NER labels and categories
LABEL_TO_CATEGORY = {
    "LABEL_0":  "Alcoholic drinks",
    "LABEL_1":  "Baking, Cooking",
    "LABEL_2":  "Breads",
    "LABEL_3":  "Cereals, Grains",
    "LABEL_4":  "Dietary Restrictions, Health, Allergens",
    "LABEL_5":  "Frozen Desserts",
    "LABEL_6":  "Prepared Meal",
    "LABEL_7":  "Fruits & Vegetables",
    "LABEL_8":  "Grains, Cereal ", 
    "LABEL_9":  "Hot Drinks, Chilled Drinks ",
    "LABEL_10": "Lactose, Diary, Eggs, Cheese, Yoghurt ",
    "LABEL_11": "Meal Kits",
    "LABEL_12": "Meat, Fish, Seafoods",
    "LABEL_13": "Rice Pasta and Pulses",
    "LABEL_14": "Snacks, Pastries, Treats, Deserts",
    "LABEL_15": "Spices",
    "LABEL_16": "World cuisine",
    "LABEL_17": "Alcoholic drinks",
    "LABEL_18": "Baking, Cooking",
    "LABEL_19": "Breads",
    "LABEL_20": "Cereals, Grains",
    "LABEL_21": "Dietary Restrictions, Health, Allergens",
    "LABEL_22": "Frozen Desserts",
    "LABEL_23": "Prepared Meal",
    "LABEL_24": "Fruits & Vegetables",
    "LABEL_25": "Grains, Cereal ",
    "LABEL_26": "Hot Drinks, Chilled Drinks ",
    "LABEL_27": "Lactose, Diary, Eggs, Cheese, Yoghurt ",
    "LABEL_28": "Meal Kits",
    "LABEL_29": "Meat, Fish, Seafoods",
    "LABEL_30": "Snacks, Pastries, Treats, Deserts",
    "LABEL_31": "Spices",
    "LABEL_32": "World cuisine"
}

def get_html_colored_text(tokens_with_labels):
    """Generates HTML string with colored spans for entities, handling SentencePiece tokenization."""
    html_parts = []
    
    for token, label in tokens_with_labels:
        # Determine if the token starts a new word (indicated by the SentencePiece prefix)
        starts_new_word = token.startswith(' ') or token.startswith('_')

        # 1. Clean up the token:
        # Remove the leading ' ' (U+2581) or underscore '_' used for word boundary marking
        clean_token = token.replace(' ', '').replace('▁', '')
        
        # 2. Define the space to precede the token in the HTML output
        pre_space = ' '
        
        # A simple heuristic: Only add a preceding space if it's a new word 
        # and not immediate punctuation.
        if starts_new_word and not clean_token.startswith(('.', ',', '!', '?', ':')):
            pre_space = '&nbsp;' # Use HTML non-breaking space for reliable visual spacing
        elif not starts_new_word and clean_token.startswith(('.', ',', '!', '?', ':')):
             # If it's punctuation attached to a previous token, remove the space.
             pre_space = ''
        else:
             # Default to a regular space if no special condition is met.
             pre_space = ' '

        color = LABEL_COLORS.get(label, "#CCCCCC") 
        
        if label != "LABEL_33" and label in LABEL_COLORS:
            # --- Tag Generation (You can customize this if needed) ---
            if (label == "LABEL_0" or label == "LABEL_17"):
                tag = "ALC"
            elif (label == "LABEL_1" or label == "LABEL_18"):
                tag = "COO"
            elif (label == "LABEL_2" or label == "LABEL_19"):
                tag = "BRE"
            elif (label == "LABEL_3" or label == "LABEL_20"):
                tag = "CER"
            elif (label == "LABEL_4" or label == "LABEL_21"):
                tag = "DIET"
            elif (label == "LABEL_5" or label == "LABEL_22"):
                tag = "ICE"
            elif (label == "LABEL_6" or label == "LABEL_23"):
                tag = "PRE"
            elif (label == "LABEL_7" or label == "LABEL_24"):
                tag = "FRU"
            elif (label == "LABEL_8" or label == "LABEL_25"):
                tag = "CER"
            elif (label == "LABEL_9" or label == "LABEL_26"):
                tag = "DRI"
            elif (label == "LABEL_10" or label == "LABEL_27"):
                tag = "LAC"
            elif (label == "LABEL_11" or label == "LABEL_28"):
                tag = "KIT"
            elif (label == "LABEL_12" or label == "LABEL_29"):
                tag = "M-F"
            elif (label == "LABEL_13"):
                tag = "RIC"
            elif (label == "LABEL_14" or label == "LABEL_30"):
                tag = "DES"
            elif (label == "LABEL_15" or label == "LABEL_31"):
                tag = "SPI"
            elif (label == "LABEL_16" or label == "LABEL_32"):
                tag = "WRLD"
            else:
                tag = label 
            # --------------------------------------------------------

            # Create a styled span for the entity
            # We strip the token just in case, and prepend the determined space.
            styled_span = f'{pre_space}<span style="background-color: {color}; padding: 3px 5px; border-radius: 4px; margin-right: 2px;">{clean_token.strip()} <sub style="font-size: 0.7em; opacity: 0.8;">{tag}</sub></span>'
            html_parts.append(styled_span)
            
        else:
            # Regular text - prepend the determined space
            html_parts.append(f"{pre_space}{clean_token.strip()}")
            
    # Join all parts and strip any excessive leading/trailing space
    final_html = "".join(html_parts).strip()
    
    # Wrap in a paragraph with style
    return f'<p style="font-size: 1.5em; line-height: 1.5;">{final_html}</p>'

# app.py

def group_entities_by_category(ner_results, label_to_category):
    """Groups extracted tokens into a dictionary based on their category name."""
    
    grouped_entities = {}
    
    current_entity = ""
    current_category = None
    
    for token, label in ner_results:
        # 1. Clean up the token (remove SentencePiece prefix)
        clean_token = token.replace(' ', '').replace('▁', '')
        
        # 2. Get the human-readable category name
        category_name = label_to_category.get(label)
        
        # Check if the token is an entity (not 'O')
        if category_name and category_name != "Outside (O)": # Assuming you map 'LABEL_33' to 'Outside (O)'
            
            # Use the base category name for grouping (e.g., strip (B/I) if you used it)
            #base_category = category_name.split(' ')[0]
            base_category = category_name

            # Determine if this token starts a new entity sequence
            # We assume B-labels start the sequence, or if the current category changes
            if 'B-' in label or not current_category or current_category != base_category:
                
                # Finalize the previous entity if one was being built
                if current_entity and current_category:
                    if current_category not in grouped_entities:
                        grouped_entities[current_category] = []
                    grouped_entities[current_category].append(current_entity.strip())
                
                # Start a new entity
                current_entity = clean_token
                current_category = base_category
            else:
                # Continue the current entity
                # Check for space: If token starts with space/underscore, add space before appending
                prefix = ' ' if token.startswith((' ', '▁')) and current_entity else ''
                current_entity += prefix + clean_token
        
        else:
            # If the current token is not an entity, finalize the previous one
            if current_entity and current_category:
                if current_category not in grouped_entities:
                    grouped_entities[current_category] = []
                grouped_entities[current_category].append(current_entity.strip())
            current_entity = ""
            current_category = None

    # Finalize the very last entity after the loop ends
    if current_entity and current_category:
        if current_category not in grouped_entities:
            grouped_entities[current_category] = []
        grouped_entities[current_category].append(current_entity.strip())
        
    return grouped_entities


def generate_summary_table_html(grouped_entities):
    """Generates a two-column table listing Category Name and the found Entities in that category."""
    
    # Only proceed if we have found entities
    if not grouped_entities:
        return "<p>No named entities found for summary table.</p>"

    # 1. Define HTML styles and start the table
    html_start = "<table><tbody>"
    
    html_row = ""
    # 2. Iterate through the grouped entities and create one row per category
    for category, entities_list in grouped_entities.items():
        # Ensure we only show categories that actually have entities (implicit check based on the dict keys)
        
        # Join the list of entities into a single string with a comma and space separator, 
        # but ensure they are not separated by <br> as in the previous single-row table.
        entities_text = ", ".join(entities_list)
        
        # Create the table row (<tr>)
        row = f'<tr><th>{category}</th><td>{entities_text}</td></tr>\n'        
        html_row += row
        
    # 3. Close the table structure
    html = html_start + html_row + "</tbody></table>"
    
    return html
    


# Function to load the model (cached for efficiency)
@st.cache_resource
def load_model():
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # Load the model
    # You might need to specify the label mapping (id2label) in your model config 
    # when saving, or load it here if needed.
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    
    return tokenizer, model



# Generates an HTML table showing the label, category, and color   
def generate_legend_html():

    html = """
    <style>
        .legend-table { 
            width: 100%; border-collapse: collapse; font-size: 0.9em; margin-top: 15px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); 
        }
        .legend-table th, .legend-table td {
            border: 1px solid #ddd; padding: 8px; text-align: left;
        }
        .legend-table th {
            background-color: #0C1991; 
        }
        .color-sample { 
            width: 30px; height: 15px; border: 1px solid #000; display: inline-block;
        }
    </style>    
    <table class="legend-table">
        <thead>
        <tr>
            <th>Generic Label</th>
            <th>Category Name</th>
            <th>Color / Tag</th>
        </tr>
        </thead>
        <tbody>
            <tr>
                <td>LABEL_0</td>
                <td>Alcoholic drinks</td>
                <td style="background-color: #FF0000;">#FF0000 ALC</td>
            </tr>
            <tr>
                <td>LABEL_1</td>
                <td>Baking, Cooking</td>
                <td style="background-color: #800000;">#800000 COO</td>
            </tr>
            <tr>
                <td>LABEL_2</td>
                <td>Breads</td>
                <td style="background-color: #800000;">#800000 BRE</td>
            </tr>
            <tr>
                <td>LABEL_3</td>
                <td>Cereals, grains</td>
                <td style="background-color: #FFD700;">#FFD700 CER</td>
            </tr>
            <tr>
                <td>LABEL_4</td>
                <td>Dietary Restrictions, Health, Allergens</td>
                <td style="background-color: #FF1493;">#FF1493 DIET</td>
            </tr>
            <tr>
                <td>LABEL_5</td>
                <td>Frozen Desserts</td>
                <td style="background-color: #ADD8E6;">#ADD8E6 ICE</td>
            </tr>
            <tr>
                <td>LABEL_6</td>
                <td>Prepared Meals</td>
                <td style="background-color: #87CEEB;">#87CEEB PRE</td>
            </tr>
            <tr>
                <td>LABEL_7</td>
                <td>Fruits & Vegetables</td>
                <td style="background-color: #006400;">#006400 FRU</td>
            </tr>
            <tr>
                <td>LABEL_8</td>
                <td>Grains, Cereals, Canned</td>
                <td style="background-color: #FFFF00;">#FFFF00 CER</td>
            </tr>
            <tr>
                <td>LABEL_9</td>
                <td>Hot Drinks, Chilled Drinks</td>
                <td style="background-color: #8B4513;">#8B4513 DRI</td>
            </tr>
            <tr>
                <td>LABEL_10</td>
                <td>Lactose, Diary, Eggs, Cheese, Yoghurt</td>
                <td style="background-color: #0000FF;">#0000FF LAC</td>
            </tr>
            <tr>
                <td>LABEL_11</td>
                <td>Meal Kits</td>
                <td style="background-color: #D2691E;">#D2691E KIT</td>
            </tr>
            <tr>
                <td>LABEL_12</td>
                <td>Meat, Fish, Seafoods</td>
                <td style="background-color: #800080;">#800080 M-F</td>
            </tr>
            <tr>
                <td>LABEL_13</td>
                <td>Rice Pasta and Pulses</td>
                <td style="background-color: #4B0082;">#4B0082 RRIC</td>
            </tr>
            <tr>
                <td>LABEL_14</td>
                <td>Snacks, Pastries, Treats, Deserts, Chocolate</td>
                <td style="background-color: #B8860B;">#B8860B DES</td>
            </tr>
            <tr>
                <td>LABEL_15</td>
                <td>Spicies, sauces</td>
                <td style="background-color: #FFA500;">#FFA500 SPI</td>
            </tr>
            <tr>
                <td>LABEL_16</td>
                <td>World cuisine</td>
                <td style="background-color: #FF00FF;">#FF00FF WRLD</td>
            </tr>
            </tbody>
    </table>
    """

    return html


# Function to perform NER inference
def perform_ner(text, tokenizer, model):
 
 # 1. Tokenize the input text
    tokens = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True,
        is_split_into_words=False # Ensure single-sentence tokenization
    )
    
    # Get the input IDs
    input_ids = tokens["input_ids"][0].tolist()
    
    # 2. Get predictions
    with torch.no_grad():
        outputs = model(**tokens)
    
    # 3. Process predictions
    # Get the predicted label IDs for the first (and only) sentence
    predictions = torch.argmax(outputs.logits, dim=-1)[0].tolist()
    
    # Get the label mapping from the model's config
    id_to_label = model.config.id2label
    
    tokens_with_labels = []
    debug_output = []
    
    # 4. Iterate and map tokens to labels
    for token_id, prediction_id in zip(input_ids, predictions):
        
        token_str = tokenizer.convert_ids_to_tokens(token_id)
        label_str = id_to_label[prediction_id]
        
        if token_str not in tokenizer.all_special_tokens:
            debug_output.append(f"Token: {token_str:<15} | Label: {label_str}")            
            tokens_with_labels.append((token_str, label_str))
    
    
    #with st.expander("🔍 **Raw Debugging Output**"):
    #    # Display the list as code/text
    #    st.code("\n".join(debug_output), language='text') 

        
    return tokens_with_labels 

# --- Streamlit UI ---

st.title("🌟 Grocery NER Demonstration App ")
st.markdown("### Enter a sentence below to see the Named Entity Recognition results from the trained Deberta model finetuned on Grocery dataset.")

# Load model and tokenizer
tokenizer, model = load_model()

# Text input widget
user_input = st.text_area(
    "Input Text", 
    "Spring: boiled new potatoes, cold and chopped into small cubes; spring onions, chopped finely; cos lettuce or spinach, shredded; peas; Summer: courgette, chopped or grated; tomato, chopped; cooked beetroot, chopped; onion, finely chopped; Autumn: carrot, peeled and grated; cucumber, chopped; plums, sliced; sweetcorn; Winter: pear, chopped; apple, chopped (splash with orange juice to stop browning); red cabbage, shredded; celery, chopped.Other ingredients: Olives, peppers, canned fruit, canned beans, cheese, hard boiled eggs, cooked meat, cooked pasta, cooked rice. Dressings: Low fat plain yogurt, low fat mayonnaise, low fat dressing, lemon or lime juice, a dash of vinegar, herbs, e.g. mint, basil, coriander, chives, parsley.", 
    height=300
)

if st.button("Run NER"):
    if user_input:
        with st.spinner("Processing..."):
            ner_results = perform_ner(user_input, tokenizer, model)

            # Define the label(s) you want to exclude (your 'Outside'/'O' labels)
            NON_ENTITY_LABEL = "LABEL_33" 

            # Use list comprehension to filter the results
            entity_table_data = [
                tup for tup in ner_results if tup[1] != NON_ENTITY_LABEL
            ]
            
            # Add a horizontal line            
            st.divider()
            st.subheader("Results")
            st.divider()

            if ner_results:
                
                # st.subheader("Visualized Entities")

                # Call the new function to generate the list of entities by category
                # Group the results using the new function
                grouped_entities = group_entities_by_category(ner_results, LABEL_TO_CATEGORY)
            
                # --- DISPLAY SUMMARY TABLE ---
                st.subheader("Summarized Entities by Category 📝")
                summary_html = generate_summary_table_html(grouped_entities)
                st.markdown(summary_html, unsafe_allow_html=True)
                #st.code(summary_html, language="html")
                st.divider()
                
                # --- DISPLAY COLORED AND TAGGED INPUT TEXT ---
                st.subheader("Text Tagged Text by Category 📝")
                st.divider()
                
                colored_html = get_html_colored_text(ner_results)
                
                # Display the HTML in Streamlit
                st.markdown(colored_html, unsafe_allow_html=True) 
                st.divider()
                
                # --- LEGEND SECTION ---
                st.subheader("Entity Color Legend 🎨")
                
                # Use the global dictionaries to generate the HTML
                legend_html = generate_legend_html()
                st.markdown(legend_html, unsafe_allow_html=True)               
                st.divider() 
                # --------------------------

                
                st.subheader("Raw Entity List (Non LABEL_33)")             
                
                # Display results in a table or structured format 

                if entity_table_data:
                    # 1. Convert the filtered list into a Pandas DataFrame for Streamlit display
                    df = pd.DataFrame(entity_table_data, columns=["Token", "Label"])
                    
                    # 2. Display the DataFrame as an interactive table
                    st.dataframe(df)
                else:
                    st.info("No named entities were detected in the input text.")
                
                # Optional: Display the text with highlighted entities (more complex but better visualization)
                # You'd need a separate function to rebuild the sentence with colors/markdown
                st.info("Found **{}** entities.".format(len(df)))
                
            else:
                st.warning("No named entities were found in the text.")
    else:
        st.error("Please enter some text to analyze.")