from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import base64
import json
from dotenv import load_dotenv
import os

load_dotenv()

def encode_image_to_base64(image_path):
    """Convert image to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def read_rules(rules_file="rules.txt"):
    """Read validation rules from text file."""
    if not Path(rules_file).exists():
        raise FileNotFoundError(f"{rules_file} not found. Please create it with your validation rules.")
    
    with open(rules_file, "r", encoding="utf-8") as f:
        rules = f.read().strip()
    
    if not rules:
        raise ValueError(f"{rules_file} is empty. Please add validation rules.")
    
    return rules

def validate_and_analyze_image(image_path, rules_text):
    """
    Validate image against rules and extract all information.
    """
    vision_model = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        max_tokens=4096
    )
    
    base64_image = encode_image_to_base64(image_path)
    
    prompt = f"""You are an intelligent image validation and analysis system.

VALIDATION RULES PROVIDED:
{rules_text}

YOUR TASK:
1. VALIDATE this image against the rules above
2. ALWAYS provide complete analysis even if validation fails

OUTPUT FORMAT (return valid JSON only):
{{
    "validation": {{
        "status": "PASS|FAIL|PARTIAL",
        "score": "X/Y rules met",
        "details": {{"rule_name": true/false, ...}},
        "reasoning": "Explain why it passed/failed"
    }},
    "summary": "Brief description of what the image shows",
    "extracted_data": {{
        "text_content": ["all visible text"],
        "detected_objects": ["objects you see"],
        "colors": ["dominant colors"],
        "any_other_relevant_data": "extract what makes sense for this image type"
    }}
}}

Be thorough in extraction regardless of validation result."""

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    )
    
    response = vision_model.invoke([message])
    content = response.content.strip()
    
    if "```json" in content:
        # Remove the opening ```json and closing ```
        content = content.replace("```json", "").replace("```", "").strip()

    elif "```" in content:
        # If it's fenced code but not json-tagged
        content = content.replace("```", "").strip()
    
    try:
        result = json.loads(content)
        return result
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON for {Path(image_path).name}: {e}")
        print(f"Raw response: {content}")
        return None

def process_all_images(input_folder="input_images", rules_file="rules.txt", output_file="output/validation_report.json"):
    """
    Process all images in folder against rules.
    Completely generic system.
    """
    # Read rules
    print("Reading validation rules...")
    rules_text = read_rules(rules_file)
    print(f"\nRules loaded:\n{'-'*60}\n{rules_text}\n{'-'*60}\n")
    
    # Get all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.webp']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(Path(input_folder).glob(ext))
    
    if not image_paths:
        print(f"No images found in {input_folder}/")
        return
    
    image_paths = sorted(image_paths)
    print(f"Found {len(image_paths)} image(s) to process\n")
    
    # Process each image
    results = []
    passed = 0
    failed = 0
    partial = 0
    
    for idx, img_path in enumerate(image_paths, 1):
        print(f"[{idx}/{len(image_paths)}] Processing: {img_path.name}...", end=" ")
        
        try:
            result = validate_and_analyze_image(str(img_path), rules_text)
            
            if result:
                result["image_name"] = img_path.name
                results.append(result)
                
                status = result["validation"]["status"]
                if status == "PASS":
                    passed += 1
                    print("PASS")
                elif status == "FAIL":
                    failed += 1
                    print("FAIL")
                else:
                    partial += 1
                    print("PARTIAL")
            else:
                print("ERROR")
        
        except Exception as e:
            print(f"ERROR: {str(e)}")
            continue
    
    # Generate report
    report = {
        "rules_used": rules_text,
        "total_images": len(image_paths),
        "summary": {
            "passed": passed,
            "failed": failed,
            "partial": partial
        },
        "results": results
    }
    
    # Save report
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)
    print(f"Total Images: {len(image_paths)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Partial: {partial}")
    print(f"\nReport saved: {output_file}")
    print("="*60)

if __name__ == "__main__":
    process_all_images()
