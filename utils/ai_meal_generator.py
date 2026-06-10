# utils/ai_meal_generator.py

import google.generativeai as genai
import json
from datetime import datetime
from config import Config
import logging
import os

logger = logging.getLogger(__name__)

class AIMealGenerator:
    """AI-powered meal plan generator using Google Gemini (FREE!)"""
    
    def __init__(self):
        # Configure Gemini
        api_key = os.environ.get('GEMINI_API_KEY') or Config.GEMINI_API_KEY
        if api_key:
            genai.configure(api_key=api_key)
            # Use the correct model name
            self.model = genai.GenerativeModel('gemini-1.5-flash')
            self.initialized = True
            print(f"AI Generator initialized with API key: {api_key[:10]}...")
        else:
            logger.warning("No Gemini API key found. AI features will be limited.")
            self.initialized = False
    
    def generate_personalized_meal_plan(self, user_profile, day, meal_type=None):
        """Generate AI-powered personalized meal plan"""
        
        if not self.initialized:
            logger.warning("AI generator not initialized. Using fallback.")
            return self._fallback_meal_plan(user_profile, day)
        
        prompt = self._create_meal_prompt(user_profile, day, meal_type)
        
        try:
            # Generate content with the model
            print("Sending request to Gemini...")
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    top_p=0.95,
                    top_k=40,
                    max_output_tokens=2048,
                )
            )
            
            # Extract text from response
            response_text = ""
            
            # Check if response has text
            if hasattr(response, 'text'):
                response_text = response.text
                print(f"Got response text directly: {len(response_text)} characters")
            
            # If no text, try to extract from candidates
            if not response_text and hasattr(response, 'candidates'):
                print(f"Checking candidates... found {len(response.candidates)}")
                for candidate in response.candidates:
                    if hasattr(candidate, 'content'):
                        if hasattr(candidate.content, 'parts'):
                            for part in candidate.content.parts:
                                if hasattr(part, 'text'):
                                    response_text += part.text
                                    print(f"Extracted {len(part.text)} characters from part")
            
            # If still no text, check for safety ratings or other issues
            if not response_text:
                print("No text found in response. Checking for safety issues...")
                if hasattr(response, 'prompt_feedback'):
                    print(f"Prompt feedback: {response.prompt_feedback}")
                if hasattr(response, 'candidates') and response.candidates:
                    for i, candidate in enumerate(response.candidates):
                        if hasattr(candidate, 'finish_reason'):
                            print(f"Candidate {i} finish reason: {candidate.finish_reason}")
                        if hasattr(candidate, 'safety_ratings'):
                            print(f"Candidate {i} safety ratings: {candidate.safety_ratings}")
            
            if not response_text:
                print("No text extracted from Gemini response - using fallback")
                return self._fallback_meal_plan(user_profile, day)
            
            # Debug: Print what we got
            print(f"Gemini Response Preview: {response_text[:200]}...")
            
            parsed_response = self._parse_gemini_response(response_text)
            
            # Validate the response
            if self._validate_meal_plan(parsed_response):
                print("Successfully parsed AI response")
                return parsed_response
            else:
                print("Invalid meal plan structure, using fallback")
                return self._fallback_meal_plan(user_profile, day)
                
        except Exception as e:
            logger.error(f"Gemini generation error: {type(e).__name__}: {str(e)}")
            print(f"Full error: {e}")
            # Fallback to enhanced traditional method
            return self._fallback_meal_plan(user_profile, day)
    
    def _create_meal_prompt(self, profile, day, meal_type=None):
        """Create detailed prompt for AI meal generation"""
        
        # Extract key information
        dietary_type = profile.get('dietary_type', 'omnivore')
        cuisine_prefs = profile.get('cuisine_preferences', ['indian'])
        
        # Format cuisine preferences
        if cuisine_prefs:
            formatted_cuisines = [c.replace('_', ' ').title() for c in cuisine_prefs]
            cuisine_str = ', '.join(formatted_cuisines)
        else:
            cuisine_str = 'Indian'
        
        calories = profile.get('daily_calories', 2000)
        
        # Simplified prompt that's less likely to trigger safety filters
        prompt = f"""Create a {dietary_type} meal plan for {day} featuring {cuisine_str} cuisine.

Daily calorie target: {calories} calories

Please provide a JSON response with exactly 4 meals (breakfast, snack, lunch, dinner) in this format:

{{
    "meals": [
        {{
            "type": "breakfast",
            "name": "Dish Name",
            "description": "Brief description",
            "ingredients": ["ingredient1", "ingredient2", "ingredient3"],
            "calories": 400,
            "prep_time": "20 minutes",
            "macros": {{"protein": 20, "carbs": 50, "fats": 15}},
            "notes": "Preparation tip"
        }},
        {{
            "type": "snack",
            "name": "Snack Name",
            "description": "Brief description",
            "ingredients": ["ingredient1", "ingredient2"],
            "calories": 200,
            "prep_time": "5 minutes",
            "macros": {{"protein": 10, "carbs": 25, "fats": 8}},
            "notes": "Healthy snack"
        }},
        {{
            "type": "lunch",
            "name": "Dish Name",
            "description": "Brief description",
            "ingredients": ["ingredient1", "ingredient2", "ingredient3", "ingredient4"],
            "calories": 600,
            "prep_time": "30 minutes",
            "macros": {{"protein": 30, "carbs": 70, "fats": 20}},
            "notes": "Main meal"
        }},
        {{
            "type": "dinner",
            "name": "Dish Name",
            "description": "Brief description",
            "ingredients": ["ingredient1", "ingredient2", "ingredient3"],
            "calories": 500,
            "prep_time": "25 minutes",
            "macros": {{"protein": 25, "carbs": 55, "fats": 18}},
            "notes": "Light dinner"
        }}
    ],
    "total_nutrition": {{
        "calories": {calories},
        "protein": 85,
        "carbs": 200,
        "fats": 61
    }},
    "meal_plan_notes": "Daily meal plan for {dietary_type} diet with {cuisine_str} cuisine"
}}

Important: Ensure the meal plan is {dietary_type} (no meat for vegetarian, no animal products for vegan).
Focus on authentic {cuisine_str} dishes."""
        
        return prompt
    
    def _parse_gemini_response(self, response_text):
        """Parse Gemini response into structured format"""
        try:
            # Clean the response text
            cleaned_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if '```json' in cleaned_text:
                start = cleaned_text.find('```json') + 7
                end = cleaned_text.rfind('```')
                if end > start:
                    cleaned_text = cleaned_text[start:end].strip()
            elif '```' in cleaned_text:
                start = cleaned_text.find('```') + 3
                end = cleaned_text.rfind('```')
                if end > start:
                    cleaned_text = cleaned_text[start:end].strip()
            
            # Try to find JSON object
            if '{' in cleaned_text and '}' in cleaned_text:
                start = cleaned_text.find('{')
                end = cleaned_text.rfind('}') + 1
                cleaned_text = cleaned_text[start:end]
            
            return json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed: {str(e)}")
            return None
    
    def _validate_meal_plan(self, meal_plan):
        """Validate that the meal plan has the required structure"""
        if not meal_plan or not isinstance(meal_plan, dict):
            return False
        
        # Check for required keys
        if 'meals' not in meal_plan or not isinstance(meal_plan['meals'], list):
            return False
        
        if len(meal_plan['meals']) == 0:
            return False
        
        # Validate each meal
        for meal in meal_plan['meals']:
            if not isinstance(meal, dict):
                return False
            required_keys = ['type', 'name', 'calories']
            if not all(key in meal for key in required_keys):
                return False
        
        return True

    def _fallback_meal_plan(self, profile, day):
        """Generate structured fallback meal plan matching Gemini output structure"""
        dietary_type = profile.get('dietary_type', 'omnivore').lower()
        calories = profile.get('daily_calories', 2000)
        
        # Calculate daily macro splits based on caloric target
        protein_g = round((calories * 0.25) / 4)
        carbs_g = round((calories * 0.50) / 4)
        fats_g = round((calories * 0.25) / 9)
        
        # Determine target meal calories (approx: B: 30%, S: 10%, L: 35%, D: 25%)
        cal_breakfast = round(calories * 0.30)
        cal_snack = round(calories * 0.10)
        cal_lunch = round(calories * 0.35)
        cal_dinner = round(calories * 0.25)
        
        # Predefined options for meal categories based on dietary type
        meals_db = {
            'vegetarian': {
                'breakfast': [
                    {"name": "Masala Oats & Greek Yogurt Bowl", "desc": "Savoury masala oats topped with a dollop of protein-rich Greek yogurt and toasted pumpkin seeds.", "ingredients": ["Rolled oats", "Greek yogurt", "Onion", "Tomato", "Spices", "Pumpkin seeds"], "prep": "15 mins", "notes": "Rich in fiber and protein to start the day."},
                    {"name": "Paneer & Vegetable Stuffed Paratha", "desc": "Whole wheat flatbread stuffed with crumbled paneer, spices, and finely chopped spinach, cooked with minimal ghee.", "ingredients": ["Whole wheat flour", "Paneer", "Spinach", "Spices", "Ghee"], "prep": "20 mins", "notes": "Serve with fresh mint chutney."}
                ],
                'snack': [
                    {"name": "Mixed Roasted Nuts & Seeds", "desc": "A handful of dry-roasted almonds, walnuts, pumpkin seeds, and sunflower seeds.", "ingredients": ["Almonds", "Walnuts", "Pumpkin seeds", "Sunflower seeds"], "prep": "2 mins", "notes": "Excellent source of healthy fats and micronutrients."},
                    {"name": "Spiced Chickpea Salad", "desc": "Boiled chickpeas tossed with chopped cucumber, tomato, coriander, lemon juice, and chaat masala.", "ingredients": ["Chickpeas", "Cucumber", "Tomato", "Lemon juice", "Chaat masala"], "prep": "10 mins", "notes": "Low glycemic index snack keeping energy levels stable."}
                ],
                'lunch': [
                    {"name": "Brown Rice with Dal Tadka & Bhindi Masala", "desc": "Nutritious brown rice paired with yellow lentil tadka, stir-fried okra, and a side of cucumber raita.", "ingredients": ["Brown rice", "Toor dal", "Okra", "Yogurt", "Spices", "Onions"], "prep": "30 mins", "notes": "A classic balanced Indian meal providing complete proteins."},
                    {"name": "Quinoa & Paneer Buddha Bowl", "desc": "Fluffy quinoa topped with grilled paneer cubes, roasted broccoli, cherry tomatoes, and tahini dressing.", "ingredients": ["Quinoa", "Paneer", "Broccoli", "Cherry tomatoes", "Tahini", "Lemon"], "prep": "25 mins", "notes": "Packed with complex carbs and antioxidants."}
                ],
                'dinner': [
                    {"name": "Mixed Vegetable Khichdi with Curd", "desc": "A comforting, light one-pot meal of rice and moong dal cooked with mixed seasonal vegetables and mild spices.", "ingredients": ["Rice", "Moong dal", "Carrots", "Beans", "Peas", "Yogurt"], "prep": "20 mins", "notes": "Easy to digest and perfect for a light evening meal."},
                    {"name": "Tofu Stir-fry with Sauteed Veggies", "desc": "Pan-seared tofu cubes tossed with bell peppers, snap peas, and mushrooms in a light soy-ginger glaze.", "ingredients": ["Tofu", "Bell peppers", "Mushrooms", "Snap peas", "Soy sauce", "Ginger"], "prep": "15 mins", "notes": "High protein, low carb dinner option."}
                ]
            },
            'vegan': {
                'breakfast': [
                    {"name": "Chia Seed & Almond Milk Pudding", "desc": "Creamy chia pudding soaked in almond milk, sweetened with maple syrup and topped with fresh berries.", "ingredients": ["Chia seeds", "Almond milk", "Maple syrup", "Mixed berries", "Vanilla extract"], "prep": "10 mins (prep ahead)", "notes": "Omega-3 rich breakfast."},
                    {"name": "Tofu Scramble on Sourdough Toast", "desc": "Crumbled tofu cooked with turmeric, nutritional yeast, spinach, and tomatoes served on toasted sourdough.", "ingredients": ["Tofu", "Sourdough bread", "Spinach", "Turmeric", "Nutritional yeast", "Tomato"], "prep": "15 mins", "notes": "Imitates scrambled eggs but 100% plant-based and high in protein."}
                ],
                'snack': [
                    {"name": "Hummus with Cucumber & Carrot Sticks", "desc": "Creamy chickpea hummus served with crunchy cucumber and carrot batons.", "ingredients": ["Chickpeas", "Tahini", "Olive oil", "Garlic", "Cucumber", "Carrots"], "prep": "5 mins", "notes": "A satisfying fiber-rich snack."},
                    {"name": "Roasted Edamame Seeds", "desc": "Crispy dry-roasted edamame beans seasoned with sea salt.", "ingredients": ["Edamame", "Sea salt"], "prep": "5 mins", "notes": "High in plant protein and crunchy satisfaction."}
                ],
                'lunch': [
                    {"name": "Chickpea & Spinach Coconut Curry with Rice", "desc": "Hearty chickpeas and fresh spinach simmered in a light coconut curry sauce, served with brown rice.", "ingredients": ["Chickpeas", "Spinach", "Coconut milk", "Brown rice", "Curry powder", "Tomato paste"], "prep": "30 mins", "notes": "A wholesome, comforting vegan meal."},
                    {"name": "Lentil Pasta Salad with Veggies & Pesto", "desc": "Lentil-based penne tossed with cherry tomatoes, black olives, baby spinach, and vegan basil pesto.", "ingredients": ["Lentil pasta", "Cherry tomatoes", "Olives", "Spinach", "Vegan pesto"], "prep": "20 mins", "notes": "Gluten-free, high-protein pasta alternative."}
                ],
                'dinner': [
                    {"name": "Sweet Potato & Black Bean Bowl", "desc": "Roasted sweet potato cubes, black beans, sweet corn, and avocado slices served over a bed of baby spinach.", "ingredients": ["Sweet potato", "Black beans", "Corn", "Avocado", "Spinach", "Lime dressing"], "prep": "25 mins", "notes": "Nutrient-dense dinner supporting muscle recovery."},
                    {"name": "Mushroom & Vegetable Stir-Fry with Quinoa", "desc": "Shiitake mushrooms and broccoli stir-fried with sesame oil, garlic, and ginger, served over quinoa.", "ingredients": ["Mushrooms", "Broccoli", "Quinoa", "Sesame oil", "Garlic", "Ginger"], "prep": "20 mins", "notes": "Rich in B-vitamins and essential minerals."}
                ]
            },
            'pescatarian': {
                'breakfast': [
                    {"name": "Smoked Salmon & Avocado Toast", "desc": "Toasted rye bread topped with mashed avocado, smoked salmon slices, capers, and dill.", "ingredients": ["Rye bread", "Avocado", "Smoked salmon", "Capers", "Dill"], "prep": "10 mins", "notes": "Rich in healthy fats and high-quality protein."},
                    {"name": "Spinach & Feta Egg Scramble", "desc": "Eggs scrambled with fresh spinach leaves, cherry tomatoes, and crumbled feta cheese.", "ingredients": ["Eggs", "Spinach", "Feta cheese", "Tomato", "Olive oil"], "prep": "12 mins", "notes": "High protein breakfast option."}
                ],
                'snack': [
                    {"name": "Canned Tuna & Whole Wheat Crackers", "desc": "Light canned tuna tossed with a touch of olive oil, lemon juice, and pepper, served with crackers.", "ingredients": ["Canned tuna", "Whole wheat crackers", "Olive oil", "Lemon juice"], "prep": "5 mins", "notes": "High-protein snack to beat afternoon cravings."},
                    {"name": "Roasted Seaweed Snacks & Walnuts", "desc": "Crispy seaweed sheets paired with a small handful of walnuts.", "ingredients": ["Seaweed sheets", "Walnuts"], "prep": "2 mins", "notes": "Rich in iodine and omega-3 fatty acids."}
                ],
                'lunch': [
                    {"name": "Grilled Salmon Bowl with Quinoa", "desc": "Succulent grilled salmon fillet served over fluffy quinoa with steamed asparagus and a lemon-dill sauce.", "ingredients": ["Salmon", "Quinoa", "Asparagus", "Lemon", "Dill", "Olive oil"], "prep": "25 mins", "notes": "Powerhouse meal of lean proteins and heart-healthy omega-3s."},
                    {"name": "Tuna Salad Salad Bowl", "desc": "Mixed salad greens topped with tuna flakes, hard-boiled egg, cherry tomatoes, green beans, and balsamic vinaigrette.", "ingredients": ["Tuna", "Mixed greens", "Egg", "Cherry tomatoes", "Green beans", "Balsamic dressing"], "prep": "15 mins", "notes": "A light and refreshing Mediterranean-style lunch."}
                ],
                'dinner': [
                    {"name": "Pan-Seared White Fish with Roasted Veggies", "desc": "Cod or tilapia fillet pan-seared with garlic-butter, served with roasted zucchini, bell peppers, and carrots.", "ingredients": ["White fish fillet", "Zucchini", "Bell peppers", "Carrots", "Garlic", "Butter"], "prep": "20 mins", "notes": "Very lean, easy-to-digest dinner."},
                    {"name": "Shrimp Stir-Fry with Broccoli & Jasmine Rice", "desc": "Juicy shrimp sautéed with broccoli florets and bell peppers in a garlic-soy sauce, served with jasmine rice.", "ingredients": ["Shrimp", "Broccoli", "Bell peppers", "Soy sauce", "Garlic", "Jasmine rice"], "prep": "20 mins", "notes": "Quick, delicious, and high in protein."}
                ]
            },
            'omnivore': {
                'breakfast': [
                    {"name": "Classic Scrambled Eggs & Chicken Sausage", "desc": "Scrambled eggs with lean chicken sausages and grilled tomatoes.", "ingredients": ["Eggs", "Chicken sausage", "Tomato", "Olive oil", "Spices"], "prep": "15 mins", "notes": "High protein classic breakfast."},
                    {"name": "Protein-Packed Oats with Boiled Eggs", "desc": "Creamy oatmeal topped with sliced bananas and chia seeds, served with two hard-boiled eggs.", "ingredients": ["Rolled oats", "Milk", "Banana", "Eggs", "Chia seeds"], "prep": "12 mins", "notes": "Good balance of slow-release carbs and fast protein."}
                ],
                'snack': [
                    {"name": "Turkey Slices & Cucumber Roll-ups", "desc": "Lean turkey breast slices rolled up around crisp cucumber spears.", "ingredients": ["Turkey breast slices", "Cucumber", "Pepper"], "prep": "5 mins", "notes": "Very low calorie, high protein snack."},
                    {"name": "Boiled Eggs with Fruit", "desc": "Two hard-boiled eggs paired with an apple or orange.", "ingredients": ["Eggs", "Apple", "Orange"], "prep": "5 mins", "notes": "Simple, portable, and nutritionally complete."}
                ],
                'lunch': [
                    {"name": "Grilled Chicken Salad with Quinoa", "desc": "Tender grilled chicken breast strips over quinoa, mixed greens, cucumber, and a light olive-oil lemon dressing.", "ingredients": ["Chicken breast", "Quinoa", "Mixed greens", "Cucumber", "Olive oil", "Lemon"], "prep": "25 mins", "notes": "Standard fitness meal rich in lean protein and complex carbs."},
                    {"name": "Indian Chicken Curry with Roti & Salad", "desc": "A aromatic homestyle chicken curry served with whole wheat rotis and a fresh cucumber-onion salad.", "ingredients": ["Chicken pieces", "Whole wheat flour", "Onions", "Tomatoes", "Spices", "Cucumber"], "prep": "35 mins", "notes": "Traditional, comforting, and nutritionally rich."}
                ],
                'dinner': [
                    {"name": "Baked Cod Fillet with Sweet Potato Mash", "desc": "Oven-baked cod fillet seasoned with herbs, served alongside sweet potato mash and steamed green beans.", "ingredients": ["Cod fillet", "Sweet potato", "Green beans", "Olive oil", "Herbs"], "prep": "25 mins", "notes": "Excellent pre-sleep meal containing lean protein and restorative carbs."},
                    {"name": "Lean Turkey Stir-Fry with Broccoli", "desc": "Ground turkey stir-fried with broccoli, bell peppers, and garlic in a light teriyaki glaze, served over brown rice.", "ingredients": ["Ground turkey", "Broccoli", "Bell peppers", "Teriyaki sauce", "Brown rice"], "prep": "20 mins", "notes": "Packed with flavor and high-quality protein."}
                ]
            }
        }

        # Fallback to omnivore database if dietary type not supported
        diet_db = meals_db.get(dietary_type, meals_db['omnivore'])
        
        # Select meals based on day to make it consistent on page refresh
        day_seed = sum(ord(c) for c in day)
        import random
        rng = random.Random(day_seed)
        
        selected_breakfast = rng.choice(diet_db['breakfast'])
        selected_snack = rng.choice(diet_db['snack'])
        selected_lunch = rng.choice(diet_db['lunch'])
        selected_dinner = rng.choice(diet_db['dinner'])
        
        # Generate meal plans list
        meals_list = [
            {
                "type": "breakfast",
                "name": selected_breakfast["name"],
                "description": selected_breakfast["desc"],
                "ingredients": selected_breakfast["ingredients"],
                "calories": cal_breakfast,
                "prep_time": selected_breakfast["prep"],
                "macros": {
                    "protein": round(protein_g * 0.30),
                    "carbs": round(carbs_g * 0.30),
                    "fats": round(fats_g * 0.30)
                },
                "notes": selected_breakfast["notes"]
            },
            {
                "type": "snack",
                "name": selected_snack["name"],
                "description": selected_snack["desc"],
                "ingredients": selected_snack["ingredients"],
                "calories": cal_snack,
                "prep_time": selected_snack["prep"],
                "macros": {
                    "protein": round(protein_g * 0.10),
                    "carbs": round(carbs_g * 0.10),
                    "fats": round(fats_g * 0.10)
                },
                "notes": selected_snack["notes"]
            },
            {
                "type": "lunch",
                "name": selected_lunch["name"],
                "description": selected_lunch["desc"],
                "ingredients": selected_lunch["ingredients"],
                "calories": cal_lunch,
                "prep_time": selected_lunch["prep"],
                "macros": {
                    "protein": round(protein_g * 0.35),
                    "carbs": round(carbs_g * 0.35),
                    "fats": round(fats_g * 0.35)
                },
                "notes": selected_lunch["notes"]
            },
            {
                "type": "dinner",
                "name": selected_dinner["name"],
                "description": selected_dinner["desc"],
                "ingredients": selected_dinner["ingredients"],
                "calories": cal_dinner,
                "prep_time": selected_dinner["prep"],
                "macros": {
                    "protein": round(protein_g * 0.25),
                    "carbs": round(carbs_g * 0.25),
                    "fats": round(fats_g * 0.25)
                },
                "notes": selected_dinner["notes"]
            }
        ]
        
        # Calculate precise totals based on individual meals
        total_cal = sum(m["calories"] for m in meals_list)
        total_prot = sum(m["macros"]["protein"] for m in meals_list)
        total_carbs = sum(m["macros"]["carbs"] for m in meals_list)
        total_fats = sum(m["macros"]["fats"] for m in meals_list)
        
        return {
            "meals": meals_list,
            "total_nutrition": {
                "calories": total_cal,
                "protein": total_prot,
                "carbs": total_carbs,
                "fats": total_fats
            },
            "meal_plan_notes": f"Fallback daily meal plan generated locally for {dietary_type.title()} diet targets. (No active Gemini API key connected)."
        }