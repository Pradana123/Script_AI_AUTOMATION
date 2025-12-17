import pandas as pd
import requests
import json
import time
import os
import yaml
from urllib.parse import quote
import logging
from datetime import datetime, timedelta
import uuid
from pathlib import Path
import asyncio
import aiohttp
import re
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from collections import Counter


def sanitize_output_text(text: str) -> str:
    if not isinstance(text, str):
        return text
    return text.replace("~", " ").strip()

class ConfigManager:
    def __init__(self):
        self.config_file = "config.yaml"
        self.ensure_config_exists()
    
    def ensure_config_exists(self):
        """Create config file if not exists"""
        if not os.path.exists(self.config_file):
            self.create_default_config()
    
    def create_default_config(self):
        """Create default config"""
        default_config = {
            'ai_providers': {
                'deepseek': {
                    'api_key': '',
                    'model': 'deepseek-llm', 
                    'endpoint': 'https://api.deepseek.com/chat/completions',
                    'timeout': 300,
                    'max_retries': 3,
                    'temperature': 0.7
                },
                'openai': {
                    'api_key': '',
                    'model': 'gpt-4o-mini',
                    'endpoint': 'https://api.openai.com/v1/chat/completions',
                    'timeout': 90,
                    'max_retries': 3,
                    'temperature': 0.7
                },
                'gemini': {
                    'api_key': '',
                    'model': 'gemini-1.5-flash',
                    'endpoint': 'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent',
                    'timeout': 90,
                    'max_retries': 3,
                    'temperature': 0.7
                }
            },
            'company_profiles': {},
            'preferences': {
                'default_language': 'id',
                'default_provider': 'deepseek',
                'output_directory': 'outputs',
                'log_directory': 'logs',
                'temp_directory': 'temp',
                'enable_auto_detection': True,
                'save_api_responses': True,
                'debug_mode': False
            },
            'processing_settings': {
                'batch_size': 10,
                'concurrent_limit': 50,
                'request_delay': 0.1,
                'semaphore_limit': 20,
                'enable_fallback': True,
                'fallback_threshold': 3
            },
            'content_settings': {
                'min_short_description': 150,
                'max_short_description': 200,
                'min_long_description': 800,
                'max_long_description': 1500,
                'keywords_per_category': 10,
                'faq_count': 5,
                'enable_seo_optimization': True,
                'keyword_density': 0.02
            },
            'last_updated': datetime.now().isoformat()
        }
        
        self.save_config(default_config)
        print(f"✅ Config file '{self.config_file}' telah dibuat dengan template default")
    
    def load_config(self):
        """Load config from file"""
        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"❌ Error loading config: {e}")
            return None
    
    def save_config(self, config):
        """Save config to file"""
        try:
            config['last_updated'] = datetime.now().isoformat()
            with open(self.config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
            return True
        except Exception as e:
            print(f"❌ Error saving config: {e}")
            return False
    
    def get_company_profile(self, config):
        """Select or create company profile"""
        profiles = config.get('company_profiles', {})
        
        if not profiles:
            print("\n📝 Belum ada company profile. Mari buat yang pertama:")
            return self.create_company_profile(config)
        
        print("\n🏢 COMPANY PROFILES:")
        print("0. Buat profile baru")
        
        profile_list = list(profiles.keys())
        for i, profile_name in enumerate(profile_list, 1):
            profile = profiles[profile_name]
            print(f"{i}. {profile_name} ({profile.get('company_name', 'N/A')} - {profile.get('company_email', 'N/A')})")
        
        while True:
            try:
                choice = input(f"\nPilih profile (0-{len(profile_list)}): ").strip()
                
                if choice == '0':
                    return self.create_company_profile(config)
                
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(profile_list):
                    selected_profile = profile_list[choice_idx]
                    print(f"✅ Menggunakan profile: {selected_profile}")
                    return profiles[selected_profile]
                else:
                    print("❌ Pilihan tidak valid!")
                    
            except ValueError:
                print("❌ Input harus berupa angka!")
    
    def create_company_profile(self, config):
        """Create new company profile"""
        print("\n📝 BUAT COMPANY PROFILE BARU:")
        
        profile_name = input("Nama Profile (misal: 'PT Lab Equipment Indonesia'): ").strip()
        if not profile_name:
            profile_name = f"Profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        company_name = input("Nama Perusahaan Lengkap: ").strip()
        company_email = input("Email Perusahaan: ").strip()
        whatsapp_number = input("Nomor WhatsApp (format: 628xxxxxxxxx): ").strip()
        company_website = input("Website Perusahaan: ").strip()
        company_tagline = input("Tagline Perusahaan: ").strip()
        company_address = input("Alamat Perusahaan: ").strip()
        company_specialization = input("Spesialisasi (misal: Laboratory Equipment, Water Analysis): ").strip()
        
        profile_data = {
            'company_name': company_name,
            'company_email': company_email,
            'whatsapp_number': whatsapp_number,
            'company_website': company_website,
            'company_tagline': company_tagline,
            'company_address': company_address,
            'company_specialization': company_specialization,
            'created_at': datetime.now().isoformat()
        }
        
        if 'company_profiles' not in config:
            config['company_profiles'] = {}
        
        config['company_profiles'][profile_name] = profile_data
        self.save_config(config)
        
        print(f"✅ Profile '{profile_name}' berhasil dibuat dan disimpan!")
        return profile_data
    
    def setup_ai_provider(self, config):
        """Setup AI provider and API key"""
        providers = config.get('ai_providers', {})
        
        print("\n🤖 AI PROVIDERS:")
        provider_list = list(providers.keys())
        
        for i, provider in enumerate(provider_list, 1):
            status = "✅ Configured" if providers[provider].get('api_key') else "❌ Not configured"
            print(f"{i}. {provider.upper()} - {status}")
        
        while True:
            try:
                choice = input(f"\nPilih provider (1-{len(provider_list)}): ").strip()
                choice_idx = int(choice) - 1
                
                if 0 <= choice_idx < len(provider_list):
                    selected_provider = provider_list[choice_idx]
                    break
                else:
                    print("❌ Pilihan tidak valid!")
            except ValueError:
                print("❌ Input harus berupa angka!")
        
        provider_config = providers[selected_provider]
        if not provider_config.get('api_key'):
            api_key = input(f"\nMasukkan {selected_provider.upper()} API Key: ").strip()
            provider_config['api_key'] = api_key
            self.save_config(config)
            print(f"✅ API Key untuk {selected_provider} berhasil disimpan!")
        else:
            print(f"✅ Menggunakan API Key tersimpan untuk {selected_provider}")
        
        return selected_provider, provider_config

class DataAnalyzer:
    """Advanced data structure analyzer using AI"""
    
    def __init__(self, logger):
        self.logger = logger
        self.column_patterns = {
            'title': ['title', 'name', 'product', 'item', 'nama', 'judul', 'produk'],
            'brand': ['brand', 'merk', 'manufacturer', 'vendor', 'merek'],
            'description': ['desc', 'keterangan', 'detail', 'info', 'deskripsi'],
            'specification': ['spec', 'spesifikasi', 'technical', 'teknis', 'other_info'],
            'category': ['category', 'kategori', 'type', 'jenis', 'group', 'klasifikasi'],
            'accessories': ['accessories', 'aksesoris', 'additional', 'tambahan', 'kelengkapan']
        }
    
    def analyze_column_similarity(self, column_name: str, target_field: str) -> float:
        """Calculate similarity score between column name and target field"""
        column_lower = column_name.lower()
        patterns = self.column_patterns.get(target_field, [target_field])
        
        # Direct match
        if target_field in column_lower:
            return 1.0
        
        # Pattern match
        for pattern in patterns:
            if pattern in column_lower:
                return 0.8
        
        # Partial match
        for pattern in patterns:
            if any(part in column_lower for part in pattern.split('_')):
                return 0.5
        
        return 0.0
    
    def analyze_content_pattern(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze content patterns in a column"""
        sample_size = min(100, len(series))
        samples = series.dropna().head(sample_size)
        
        if samples.empty:
            return {'type': 'empty', 'confidence': 0}
        
        # Calculate statistics
        avg_length = samples.astype(str).str.len().mean()
        has_numbers = samples.astype(str).str.contains(r'\d').sum() / len(samples)
        has_special = samples.astype(str).str.contains(r'[^\w\s]').sum() / len(samples)
        unique_ratio = len(samples.unique()) / len(samples)
        
        # Detect JSON content
        json_count = 0
        for val in samples.head(10):
            try:
                if isinstance(val, str) and (val.startswith('{') or val.startswith('[')):
                    json.loads(val)
                    json_count += 1
            except:
                pass
        
        is_json = json_count >= 3
        
        return {
            'avg_length': avg_length,
            'has_numbers': has_numbers,
            'has_special': has_special,
            'unique_ratio': unique_ratio,
            'is_json': is_json,
            'sample_values': samples.head(3).tolist()
        }
    
    def auto_detect_mapping(self, df: pd.DataFrame, ai_caller=None) -> Dict[str, Dict]:
        """Auto-detect column mapping using AI analysis"""
        self.logger.info("🔍 Starting AI-powered column auto-detection...")
        
        mapping = {}
        columns_info = {}
        
        # First pass: analyze all columns
        for col in df.columns:
            pattern_analysis = self.analyze_content_pattern(df[col])
            columns_info[col] = pattern_analysis
        
        # If AI caller is available, use it for better detection
        if ai_caller and self.should_use_ai_detection(df):
            try:
                ai_mapping = self.detect_with_ai(df, columns_info, ai_caller)
                if ai_mapping:
                    return ai_mapping
            except Exception as e:
                self.logger.warning(f"AI detection failed, falling back to pattern matching: {e}")
        
        # Fallback to pattern-based detection
        target_fields = ['title', 'brand', 'description', 'specification', 'accessories', 'category']
        
        for field in target_fields:
            best_match = None
            best_score = 0
            
            for col in df.columns:
                # Skip already mapped columns
                if any(col == m.get('suggested_column') for m in mapping.values() if m):
                    continue
                
                # Calculate similarity score
                name_score = self.analyze_column_similarity(col, field)
                content_analysis = columns_info[col]
                
                # Adjust score based on content
                if field == 'title' and content_analysis['avg_length'] < 200:
                    name_score *= 1.2
                elif field == 'description' and content_analysis['avg_length'] > 100:
                    name_score *= 1.2
                elif field == 'specification' and (content_analysis['is_json'] or content_analysis['has_special'] > 0.5):
                    name_score *= 1.3
                
                if name_score > best_score:
                    best_score = name_score
                    best_match = col
            
            if best_match and best_score > 0.3:
                mapping[field] = {
                    'suggested_column': best_match,
                    'confidence': int(best_score * 100),
                    'extraction_method': 'pattern_match',
                    'content_analysis': columns_info[best_match]
                }
            else:
                mapping[field] = None
        
        return mapping
    
    def should_use_ai_detection(self, df: pd.DataFrame) -> bool:
        """Determine if AI detection should be used"""
        # Use AI for complex structures or non-standard column names
        standard_columns = set()
        for patterns in self.column_patterns.values():
            standard_columns.update(patterns)
        
        matching_columns = sum(1 for col in df.columns if any(p in col.lower() for p in standard_columns))
        
        return matching_columns < len(self.column_patterns) * 0.5
    
    def detect_with_ai(self, df: pd.DataFrame, columns_info: Dict, ai_caller) -> Optional[Dict]:
        """Use AI to detect column mapping"""
        # Prepare column summary
        columns_summary = []
        for col in df.columns[:20]:  # Limit to first 20 columns
            info = columns_info[col]
            sample_values = df[col].dropna().head(3).tolist()
            columns_summary.append({
                'column_name': col,
                'avg_length': info['avg_length'],
                'sample_values': [str(v)[:100] for v in sample_values]
            })
        
        prompt = f"""Analyze these columns and map them to product data fields.

Available columns:
{json.dumps(columns_summary, indent=2)}

Map to these fields: title, brand, description, specification, accessories, category

Return ONLY a JSON object with this structure:
{{
    "title": "column_name_for_title",
    "brand": "column_name_for_brand", 
    "description": "column_name_for_description",
    "specification": "column_name_for_specification",
    "accessories": "column_name_for_accessories",
    "category": "column_name_for_category"
}}

Use null for fields that don't have a matching column."""

        try:
            response = ai_caller(prompt)
            ai_mapping = self.extract_json_from_response(response)
            
            if ai_mapping:
                # Convert to internal format
                result = {}
                for field, column in ai_mapping.items():
                    if column and column in df.columns:
                        result[field] = {
                            'suggested_column': column,
                            'confidence': 85,
                            'extraction_method': 'ai_detection',
                            'content_analysis': columns_info.get(column, {})
                        }
                    else:
                        result[field] = None
                
                self.logger.info("✅ AI column detection successful")
                return result
                
        except Exception as e:
            self.logger.warning(f"AI detection error: {e}")
        
        return None
    


    def extract_json_from_response(self, response: str) -> Optional[Dict]:
        """Extract JSON from AI response (tahan terhadap ```json ... ```)."""
        if not response:
            return None

        text = str(response).strip()

        # 1) Jika ada code fence ``` atau ```json, buang baris pertama & terakhir
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        # 2) Ambil substring dari { pertama sampai } terakhir
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None

        candidate = text[start:end + 1]

        # 3) Coba parse langsung
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # 4) Coba perbaiki koma berlebih (trailing commas)
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                return None


        text = str(response).strip()

        # 1) Jika ada code fence ``` atau ```json, buang baris pertama & terakhir
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        # 2) Ambil substring dari { pertama sampai } terakhir
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None

        candidate = text[start:end + 1]

        # 3) Coba parse langsung
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # 4) Coba perbaiki koma berlebih (trailing commas)
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                return None


class SEOKeywordGenerator:
    """Advanced SEO keyword generator"""
    
    def __init__(self, language: str = 'id'):
        self.language = language
        self.keyword_categories = {
            'short_tail': [],
            'long_tail': [],
            'lsi': [],
            'transactional': [],
            'brand': [],
            'technical': [],
            'local': [],
            'question': []
        }
    
    def generate_keywords(self, product_data: Dict, brand: str) -> Dict[str, List[str]]:
        """Generate comprehensive keyword sets"""
        title = product_data.get('title', '')
        category = product_data.get('category', '')
        description = product_data.get('description', '')
        specification = product_data.get('specification', '')
        
        # Parse specification if JSON
        spec_data = {}
        if isinstance(specification, str) and specification.strip().startswith('{'):
            try:
                spec_data = json.loads(specification)
            except:
                pass
        
        # Extract key terms
        self._extract_short_tail(title, category)
        self._extract_long_tail(title, category, brand)
        self._extract_lsi(description, spec_data)
        self._extract_transactional(title, brand)
        self._extract_brand(brand, title, category)
        self._extract_technical(spec_data, description)
        self._extract_local(title, category)
        self._extract_question(title, category)
        
        # Remove duplicates and filter
        for key in self.keyword_categories:
            self.keyword_categories[key] = list(set(self.keyword_categories[key]))[:10]
        
        return self.keyword_categories
    
    def _extract_short_tail(self, title: str, category: str):
        """Extract short tail keywords (1-2 words)"""
        # From title
        title_words = re.findall(r'\b[A-Za-z]+\b', title)
        important_words = [w for w in title_words if len(w) > 3]
        
        # Common patterns
        if 'meter' in title.lower():
            self.keyword_categories['short_tail'].append('meter')
        if 'analyzer' in title.lower():
            self.keyword_categories['short_tail'].append('analyzer')
        
        # Category-based
        if category:
            cat_words = category.split()[:2]
            self.keyword_categories['short_tail'].extend(cat_words)
        
        # Title-based combinations
        if len(important_words) >= 2:
            self.keyword_categories['short_tail'].append(f"{important_words[0]} {important_words[1]}")
    
    def _extract_long_tail(self, title: str, category: str, brand: str):
        """Extract long tail keywords (3-5 words)"""
        if self.language == 'id':
            templates = [
                f"jual {title.lower()}",
                f"{title.lower()} terbaik",
                f"harga {title.lower()} murah",
                f"distributor {brand.lower()} indonesia",
                f"supplier {category.lower()} jakarta",
                f"{title.lower()} untuk laboratorium",
                f"alat {category.lower()} berkualitas"
            ]
        else:
            templates = [
                f"buy {title.lower()} online",
                f"best {title.lower()} price",
                f"{brand.lower()} {category.lower()} supplier",
                f"{title.lower()} for laboratory",
                f"professional {category.lower()} equipment"
            ]
        
        self.keyword_categories['long_tail'].extend(templates[:5])
    
    def _extract_lsi(self, description: str, spec_data: Dict):
        """Extract LSI (Latent Semantic Indexing) keywords"""
        lsi_terms = []
        
        # Common related terms
        if self.language == 'id':
            lsi_map = {
                'meter': ['pengukur', 'alat ukur', 'sensor', 'detektor'],
                'analyzer': ['analisa', 'penganalisa', 'pemeriksaan'],
                'laboratory': ['laboratorium', 'lab', 'riset', 'penelitian'],
                'accuracy': ['akurasi', 'presisi', 'ketepatan'],
                'calibration': ['kalibrasi', 'penyetelan', 'adjustment']
            }
        else:
            lsi_map = {
                'meter': ['measurement', 'gauge', 'sensor', 'detector'],
                'analyzer': ['analysis', 'testing', 'examination'],
                'laboratory': ['lab', 'research', 'scientific'],
                'accuracy': ['precision', 'exact', 'reliable'],
                'calibration': ['adjustment', 'tuning', 'setup']
            }
        
        # Check description for key terms
        desc_lower = description.lower()
        for key, values in lsi_map.items():
            if key in desc_lower:
                lsi_terms.extend(values)
        
        # From specifications
        if spec_data:
            if 'accuracy' in str(spec_data):
                lsi_terms.extend(['akurasi', 'presisi'] if self.language == 'id' else ['accuracy', 'precision'])
            if 'display' in str(spec_data):
                lsi_terms.extend(['layar', 'tampilan'] if self.language == 'id' else ['display', 'screen'])
            if 'memory' in str(spec_data):
                lsi_terms.extend(['penyimpanan', 'data'] if self.language == 'id' else ['storage', 'data'])
        
        self.keyword_categories['lsi'].extend(lsi_terms[:8])
    
    def _extract_transactional(self, title: str, brand: str):
        """Extract transactional keywords"""
        if self.language == 'id':
            trans_keywords = [
                f"beli {title.lower()}",
                f"harga {brand.lower()}",
                f"jual {title.lower()}",
                f"promo {brand.lower()}",
                f"diskon {title.lower()}",
                "garansi resmi",
                "cicilan 0%",
                "gratis ongkir"
            ]
        else:
            trans_keywords = [
                f"buy {title.lower()}",
                f"{brand.lower()} price",
                f"order {title.lower()}",
                f"{brand.lower()} discount",
                f"{title.lower()} sale",
                "official warranty",
                "free shipping",
                "best deal"
            ]
        
        self.keyword_categories['transactional'].extend(trans_keywords[:6])
    
    def _extract_brand(self, brand: str, title: str, category: str):
        """Extract brand keywords - IMPORTANT: No competitor brands"""
        brand_keywords = [
            brand,
            f"{brand} {category}",
            f"{brand} {title}",
            f"{brand} original",
            f"{brand} asli" if self.language == 'id' else f"{brand} genuine",
            f"{brand} resmi" if self.language == 'id' else f"{brand} official"
        ]
        
        # Filter out any potential competitor brand mentions
        filtered = []
        for keyword in brand_keywords:
            if brand.lower() in keyword.lower():
                filtered.append(keyword)
        
        self.keyword_categories['brand'].extend(filtered[:5])
    
    def _extract_technical(self, spec_data: Dict, description: str):
        """Extract technical keywords from specifications"""
        technical_terms = []
        
        # From spec data
        if spec_data:
            # Extract measurements
            spec_str = json.dumps(spec_data)
            
            # Find patterns like "0.01 mg/L", "±0.2%", etc
            measurements = re.findall(r'[\d.]+\s*[a-zA-Z/%]+', spec_str)
            technical_terms.extend(measurements[:5])
            
            # Extract technical features
            if 'specifications' in spec_data:
                specs = spec_data['specifications']
                if isinstance(specs, dict):
                    for key, value in specs.items():
                        if 'accuracy' in key or 'range' in key or 'resolution' in key:
                            technical_terms.append(f"{key}: {value}")
        
        # From description
        tech_patterns = [
            r'\b\d+\s*inch\b',
            r'\b\d+\s*point[s]?\s*calibration\b',
            r'\bUSB\b',
            r'\bLCD\b',
            r'\bTFT\b',
            r'\b\d+\s*data\s*set[s]?\b'
        ]
        
        for pattern in tech_patterns:
            matches = re.findall(pattern, description, re.IGNORECASE)
            technical_terms.extend(matches)
        
        self.keyword_categories['technical'].extend(technical_terms[:8])
    
    def _extract_local(self, title: str, category: str):
        """Extract local SEO keywords"""
        if self.language == 'id':
            cities = ['jakarta', 'surabaya', 'bandung', 'medan', 'semarang']
            local_keywords = []
            
            for city in cities[:3]:
                local_keywords.extend([
                    f"{title.lower()} {city}",
                    f"jual {category.lower()} {city}",
                    f"toko {category.lower()} {city}"
                ])
        else:
            cities = ['indonesia', 'jakarta', 'java']
            local_keywords = []
            
            for city in cities[:3]:
                local_keywords.extend([
                    f"{title.lower()} {city}",
                    f"{category.lower()} supplier {city}"
                ])
        
        self.keyword_categories['local'].extend(local_keywords[:5])
    
    def _extract_question(self, title: str, category: str):
        """Extract question-based keywords"""
        if self.language == 'id':
            questions = [
                f"apa itu {title.lower()}",
                f"cara menggunakan {category.lower()}",
                f"harga {title.lower()} berapa",
                f"dimana beli {category.lower()}",
                f"bagaimana memilih {category.lower()}"
            ]
        else:
            questions = [
                f"what is {title.lower()}",
                f"how to use {category.lower()}",
                f"{title.lower()} price",
                f"where to buy {category.lower()}",
                f"how to choose {category.lower()}"
            ]
        
        self.keyword_categories['question'].extend(questions[:4])

class AIContentGenerator:
    """Enhanced AI content generator with SEO focus"""
    
    def __init__(self, config: Dict, company_profile: Dict, language: str, logger):
        self.config = config
        self.company_profile = company_profile
        self.language = language
        self.logger = logger
        self.debug_mode = config.get('preferences', {}).get('debug_mode', False)
        self.save_responses = config.get('preferences', {}).get('save_api_responses', True)
        
        # Content settings
        self.content_settings = config.get('content_settings', {})
        
        # SEO keyword generator
        self.seo_generator = SEOKeywordGenerator(language)
        
        # Response cache for debugging
        self.response_cache = []
    
    def create_analysis_prompt(self, product_data: Dict) -> str:
        """Create optimized analysis prompt with keyword focus"""
        lang_instruction = "dalam Bahasa Indonesia" if self.language == 'id' else "in English"
        
        # Extract key information
        title = product_data.get('title', 'Unknown Product')
        brand = product_data.get('brand', 'Unknown Brand')
        description = product_data.get('description', '')
        category = product_data.get('category', 'General')
        specification = product_data.get('specification', '')
        
        # Parse specification if it's JSON
        spec_text = specification
        spec_features = []
        if isinstance(specification, str) and specification.strip().startswith('{'):
            try:
                spec_dict = json.loads(specification)
                spec_text = self.format_specification(spec_dict)
                spec_features = self.extract_key_features(spec_dict)
            except:
                spec_text = specification
        
        prompt = f"""Analyze this product for SEO content generation {lang_instruction}.

PRODUCT DATA:
Title: {title}
Brand: {brand}
Category: {category}
Description: {description[:1000]}
Key Specifications: {spec_text[:500]}

IMPORTANT RULES:
1. Create diverse, specific keywords for each category
2. NO competitor brand names - only use "{brand}"
3. Extract ALL unique features from description and specifications
4. Identify target industries based on product type
5. Create compelling value propositions

RETURN ONLY THIS JSON:
{{
    "title_enhanced": "SEO-optimized title with brand and key feature",
    "category_specific": "most specific product category",
    "target_industries": ["industry1", "industry2", "industry3", "industry4"],
    "unique_features": [
        "specific feature 1 from description",
        "specific feature 2 from specs",
        "specific feature 3",
        "specific feature 4",
        "specific feature 5"
    ],
    "technical_specifications": [
        "key spec 1 with value",
        "key spec 2 with value",
        "key spec 3 with value"
    ],
    "applications": ["use case 1", "use case 2", "use case 3"],
    "value_propositions": [
        "specific benefit 1",
        "specific benefit 2",
        "specific benefit 3"
    ],
    "competitive_advantages": ["advantage 1", "advantage 2", "advantage 3"]
}}

IMPORTANT: Extract ACTUAL features from the description, not generic ones."""
        
        return prompt
    
    def create_content_prompt(self, product_data: Dict, analysis_data: Dict, keywords: Dict) -> str:
        """Create content generation prompt with keyword integration"""
        lang_instruction = "dalam Bahasa Indonesia" if self.language == 'id' else "in English"
        
        # Extract enhanced data
        title = analysis_data.get('title_enhanced', product_data.get('title', ''))
        features = analysis_data.get('unique_features', [])
        industries = analysis_data.get('target_industries', ['general industry'])
        value_props = analysis_data.get('value_propositions', [])
        tech_specs = analysis_data.get('technical_specifications', [])
        applications = analysis_data.get('applications', [])
        
        # Original description for reference
        original_desc = product_data.get('description', '')
        
        # Company info
        company = self.company_profile['company_name']
        email = self.company_profile['company_email']
        whatsapp = self.company_profile['whatsapp_number']
        website = self.company_profile.get('company_website', '')
        tagline = self.company_profile.get('company_tagline', '')
        specialization = self.company_profile.get('company_specialization', '')
        
        # WhatsApp message with product context
        if self.language == 'id':
            wa_message = f"Halo {company}, saya tertarik dengan {title}. Mohon informasi detail mengenai spesifikasi, harga, dan ketersediaan produk. Terima kasih."
        else:
            wa_message = f"Hello {company}, I'm interested in {title}. Please provide detailed information about specifications, pricing, and availability. Thank you."
        
        wa_url = f"https://wa.me/{whatsapp}?text={quote(wa_message)}"
        
        # Format keywords for prompt
        keywords_formatted = json.dumps(keywords, indent=2, ensure_ascii=False)
        
        prompt = f"""Create comprehensive SEO-optimized content {lang_instruction}.

PRODUCT: {title}
ORIGINAL DESCRIPTION TO ENHANCE:
{original_desc}

EXTRACTED DATA:
- Features: {', '.join(features)}
- Tech Specs: {', '.join(tech_specs)}
- Industries: {', '.join(industries)}
- Applications: {', '.join(applications)}
- Benefits: {', '.join(value_props)}

SEO KEYWORDS TO INTEGRATE NATURALLY:
{keywords_formatted}

COMPANY INFO:
- Name: {company}
- Email: {email}
- WhatsApp URL: {wa_url}
- Website: {website}
- Tagline: {tagline}
- Specialization: {specialization}

RETURN ONLY THIS JSON:
{{
    "short_description": "150-200 chars with primary keywords and main benefit",
    
    "long_description": "Tuliskan deskripsi produk lengkap berbahasa Indonesia untuk [[NAMA_PRODUK]]. Gunakan gaya copywriter teknis alat ukur yang profesional dan mudah dipahami. Setiap paragraf harus berisi 3–5 kalimat agar tidak terlalu pendek dan tetap natural.

Gunakan struktur berikut dalam format Markdown:

Jelaskan konteks industri dan permasalahan utama jika pengukuran tidak akurat. Uraikan risiko terhadap kualitas, keselamatan, atau kepatuhan standar, lalu jelaskan bahwa [[NAMA_PRODUK]] menjadi solusi yang lebih stabil, efisien, dan terpercaya. Pastikan paragraf pembuka terdiri dari 3–5 kalimat yang tersusun rapi.

## Mengapa [[NAMA_PRODUK]] Penting
Buat 4 bullet yang menjelaskan keunggulan teknis utama dan manfaat praktisnya.
Akhiri dengan satu paragraf ringkasan (3–5 kalimat) yang menjelaskan kenapa alat ini penting bagi pengguna profesional.

## Teknologi/Metode
Jelaskan prinsip kerja, teknologi atau mekanisme utama, komponen penting, dan perbedaan dibanding metode manual lama. Gunakan paragraf 3–5 kalimat yang mengalir dan mudah dipahami namun tetap teknis.

## Quality Control & Use Case
Buat bullet list berisi contoh aplikasi di dunia nyata (QC produksi, inspeksi, laboratorium, pendidikan, dan konteks lain yang relevan).
Tambahkan satu paragraf pendek (3–4 kalimat) yang menjelaskan bagaimana alat ini membantu menjaga konsistensi mutu dan kepatuhan standar.

## Fitur Unggulan
Buat 5–7 bullet fitur yang menggabungkan spesifikasi teknis dengan manfaat praktis bagi pengguna.

## Pengguna Ideal
Tuliskan dalam paragraf 3–4 kalimat siapa saja yang paling tepat menggunakan alat ini (teknisi QC, operator, laboratorium, konsultan, atau pelaku industri terkait).

## Cara Pakai Singkat
Buat 4–7 langkah praktis dari persiapan alat, pemasangan sensor/pegas/sampel, hingga pembacaan hasil dan pencatatan data.

## FAQ Singkat
Buat 5 pasang pertanyaan–jawaban singkat yang relevan (misalnya tentang akurasi, kalibrasi, perawatan, area penggunaan, dan garansi).

## Harga & Konsultasi
Tutup dengan satu paragraf persuasif (3–4 kalimat) yang mengajak pembaca menghubungi CV. Java Multi Mandiri untuk konsultasi dan penawaran harga tanpa mencantumkan angka pasti. Sertakan ajakan untuk menghubungi WhatsApp {whatsapp} dan email {email} secara jelas.",
    "bullet_points": [
        "Feature 1 with keyword integration",
        "Feature 2 with technical detail", 
        "Feature 3 with benefit",
        "Feature 4 with application",
        "Feature 5 with unique advantage"
    ],
    
    "faq": [
        {{"q": "What typical problem in the target industries does this product solve?", "a": "Describe a concrete pain point in daily operation, then explain how the product becomes a practical solution."}},
        {{"q": "How can this product improve process efficiency or reduce downtime?", "a": "Explain the before-after situation in the workflow and how the product helps save time and cost."}},
        {{"q": "How does this product improve measurement accuracy and data consistency compared to older methods?", "a": "Relate to common issues like inconsistent readings, frequent recalibration, or manual re-checks, and show how the product solves them."}},
        {{"q": "What quality, safety, or compliance risks can be reduced by using this product?", "a": "Connect to standards or regulations in the industry and show how the product supports more controlled and traceable processes."}},
        {{"q": "How should companies implement this product as a solution in their existing workflow?", "a": "Give practical tips on deployment, who should operate it, and how your company can support implementation."}}
    ],
    
    "meta_description": "155-160 chars with primary keyword, brand, and benefit",
    
    "cta_text": "Compelling 2-3 sentence CTA with WhatsApp link {wa_url} and urgency"
}}

IMPORTANT: 
- Long description MUST be 800+ words
- Include ALL original features
- Integrate keywords naturally, not forced
- Make WhatsApp link clickable
- Do NOT write raw URLs (e.g. starting with "http" or "https"), termasuk "https://uji.co.id/..." dalam teks.
- Jika ingin menyebut halaman kontak atau website, cukup sebutkan dalam kata-kata biasa (misalnya "halaman Contact Us di website kami") tanpa menuliskan URL mentah.
- End with strong, specific CTA"""
        
        return prompt
    
    def format_specification(self, spec_dict: Dict) -> str:
        """Format specification dict to readable text"""
        formatted = []
        
        def extract_values(obj, prefix=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, dict):
                        extract_values(value, f"{prefix}{key}: ")
                    else:
                        formatted.append(f"{prefix}{key}: {value}")
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str):
                        formatted.append(f"{prefix}{item}")
        
        extract_values(spec_dict)
        return "; ".join(formatted[:20])  # Limit to first 20 specs
    
    def extract_key_features(self, spec_dict: Dict) -> List[str]:
        """Extract key features from specification"""
        features = []
        
        # Priority specs to extract
        priority_keys = ['accuracy', 'range', 'resolution', 'display', 'memory', 
                        'calibration', 'interface', 'dimensions', 'weight']
        
        def search_specs(obj, current_path=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    key_lower = key.lower()
                    if any(p in key_lower for p in priority_keys):
                        if isinstance(value, dict):
                            search_specs(value, f"{key}: ")
                        else:
                            features.append(f"{current_path}{key}: {value}")
                    elif isinstance(value, dict):
                        search_specs(value)
        
        search_specs(spec_dict)
        return features[:10]
    

    def extract_json_from_response(self, response: str) -> Optional[Dict]:
        """Extract JSON from AI response (tahan terhadap ```json ... ```)."""
        if not response:
            return None

        text = str(response).strip()

        # 1) Jika ada code fence ``` atau ```json, buang baris pertama & terakhir
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        # 2) Ambil substring dari { pertama sampai } terakhir
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None

        candidate = text[start:end + 1]

        # 3) Coba parse langsung
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # 4) Coba perbaiki koma berlebih (trailing commas)
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                return None

    
    def create_comprehensive_content(self, product_data: Dict, analysis_data: Dict, keywords: Dict) -> Dict:
        """Create comprehensive content when AI fails"""
        title = analysis_data.get('title_enhanced', f"{product_data.get('brand', '')} {product_data.get('title', '')}")
        features = analysis_data.get('unique_features', [])
        industries = analysis_data.get('target_industries', ['laboratorium', 'industri'])
        tech_specs = analysis_data.get('technical_specifications', [])
        applications = analysis_data.get('applications', [])
        value_props = analysis_data.get('value_propositions', [])
        
        # Company info
        company = self.company_profile['company_name']
        email = self.company_profile['company_email']
        whatsapp = self.company_profile['whatsapp_number']
        website = self.company_profile.get('company_website', '')
        tagline = self.company_profile.get('company_tagline', '')
        
        # Generate WhatsApp URL
        wa_message = f"Halo {company}, saya tertarik dengan {title}. Mohon informasi detail mengenai spesifikasi, harga, dan ketersediaan produk."
        wa_url = f"https://wa.me/{whatsapp}?text={quote(wa_message)}"
        
        # Short description with keywords
        short_desc = self._generate_short_description(title, features, keywords)
        
        # Long description with all content
        long_desc = self._generate_long_description(
            product_data, analysis_data, keywords, 
            company, email, wa_url, website, tagline
        )
        
        # Bullet points
        bullet_points = self._generate_bullet_points(features, tech_specs, value_props)
        
        # FAQ
        faq = self._generate_faq(title, features, tech_specs, company, email, wa_url)
        
        # Meta description
        meta_desc = f"{title} - {features[0] if features else 'Solusi terbaik'} untuk {industries[0]}. {company} menyediakan {keywords['brand'][0]} original dengan garansi resmi."[:160]
        
        # CTA
        cta = f"Dapatkan {title} dengan harga terbaik hanya di {company}! Konsultasi gratis dan garansi resmi tersedia. Hubungi kami sekarang via WhatsApp: {wa_url} atau email: {email}. Promo terbatas!"
        
        return {
            'short_description': short_desc,
            'long_description': long_desc,
            'bullet_points': bullet_points,
            'faq': faq,
            'meta_description': meta_desc,
            'cta_text': cta
        }
    
    def _generate_short_description(self, title: str, features: List[str], keywords: Dict) -> str:
        """Generate short description with keyword integration"""
        primary_keywords = keywords.get('short_tail', [])
        brand_keywords = keywords.get('brand', [])
        
        feature_text = features[0] if features else "solusi profesional"
        keyword_text = primary_keywords[0] if primary_keywords else ""
        
        if self.language == 'id':
            return f"{title} - {feature_text} untuk {keyword_text}. {brand_keywords[0] if brand_keywords else ''} dengan teknologi terkini, akurasi tinggi, dan garansi resmi. Solusi terpercaya untuk kebutuhan profesional Anda."[:200]
        else:
            return f"{title} - {feature_text} for {keyword_text}. {brand_keywords[0] if brand_keywords else ''} with cutting-edge technology, high accuracy, and official warranty. Your trusted solution for professional needs."[:200]
    
    def _generate_long_description(self, product_data: Dict, analysis_data: Dict, 
                                  keywords: Dict, company: str, email: str, 
                                  wa_url: str, website: str, tagline: str) -> str:
        """Generate comprehensive long description"""
        title = analysis_data.get('title_enhanced', product_data.get('title', ''))
        brand = product_data.get('brand', '')
        original_desc = product_data.get('description', '')
        features = analysis_data.get('unique_features', [])
        tech_specs = analysis_data.get('technical_specifications', [])
        industries = analysis_data.get('target_industries', [])
        applications = analysis_data.get('applications', [])
        value_props = analysis_data.get('value_propositions', [])
        
        # Parse original description for features
        original_features = re.findall(r'[•·]\s*([^•·\n]+)', original_desc)
        
        paragraphs = []
        
        # Paragraph 1: Introduction with short-tail keywords
        intro = f"""## {title}

{title} merupakan {keywords['short_tail'][0] if keywords.get('short_tail') else 'perangkat'} profesional yang dirancang khusus untuk memenuhi kebutuhan {', '.join(industries[:2])}. Sebagai produk unggulan dari {brand}, {keywords['brand'][0] if keywords.get('brand') else title} telah terbukti memberikan performa optimal dengan {features[0] if features else 'teknologi terkini'}. {company} dengan bangga mempersembahkan solusi terbaik untuk meningkatkan efisiensi dan akurasi dalam berbagai aplikasi {industries[0] if industries else 'profesional'}."""
        
        paragraphs.append(intro)
        
        # Paragraph 2: Enhanced original features with LSI keywords
        if original_features:
            features_para = f"""### Fitur Unggulan {title}

Dilengkapi dengan berbagai fitur canggih yang menjadikan {keywords['brand'][1] if len(keywords.get('brand', [])) > 1 else title} pilihan utama para profesional:

"""
            for feat in original_features[:10]:
                features_para += f"• {feat.strip()}\n"
            
            features_para += f"""
Setiap fitur dirancang dengan {keywords['lsi'][0] if keywords.get('lsi') else 'presisi'} tinggi untuk memastikan {keywords['lsi'][1] if len(keywords.get('lsi', [])) > 1 else 'akurasi'} hasil pengukuran. Sistem {keywords['lsi'][2] if len(keywords.get('lsi', [])) > 2 else 'kalibrasi'} yang mudah memungkinkan pengguna mendapatkan data yang konsisten dan dapat diandalkan."""
        else:
            features_para = f"""### Keunggulan {title}

{brand} {keywords['short_tail'][1] if len(keywords.get('short_tail', [])) > 1 else 'meter'} ini menawarkan:
{chr(10).join(f'• {feat}' for feat in features[:5])}

Dengan {keywords['lsi'][0] if keywords.get('lsi') else 'teknologi'} terdepan, produk ini memberikan {keywords['lsi'][1] if len(keywords.get('lsi', [])) > 1 else 'performa'} yang unggul di kelasnya."""
        
        paragraphs.append(features_para)
        
        # Paragraph 3: Technical specifications with technical keywords
        tech_para = f"""### Spesifikasi Teknis {keywords['technical'][0] if keywords.get('technical') else ''}

{title} hadir dengan spesifikasi yang impresif:

"""
        if tech_specs:
            for spec in tech_specs[:8]:
                tech_para += f"• {spec}\n"
        else:
            # Extract from original description
            tech_matches = re.findall(r'(\w+):\s*([^,\n]+)', original_desc)
            for match in tech_matches[:5]:
                tech_para += f"• {match[0]}: {match[1]}\n"
        
        tech_para += f"""
Spesifikasi {keywords['technical'][1] if len(keywords.get('technical', [])) > 1 else 'teknis'} ini memastikan {brand} {keywords['technical'][2] if len(keywords.get('technical', [])) > 2 else 'meter'} dapat beroperasi optimal dalam berbagai kondisi lingkungan kerja."""
        
        paragraphs.append(tech_para)
        
        # Paragraph 4: Applications with long-tail keywords
        app_para = f"""### Aplikasi dan Penggunaan

{keywords['long_tail'][0] if keywords.get('long_tail') else f'{title} untuk laboratorium'} sangat ideal untuk:

"""
        if applications:
            for app in applications:
                app_para += f"• {app}\n"
        else:
            for industry in industries[:4]:
                app_para += f"• Aplikasi {industry}\n"
        
        app_para += f"""
{keywords['long_tail'][1] if len(keywords.get('long_tail', [])) > 1 else f'Distributor {brand} Indonesia'} seperti {company} memahami kebutuhan spesifik setiap industri. Tim ahli kami siap membantu Anda memilih {keywords['long_tail'][2] if len(keywords.get('long_tail', [])) > 2 else 'solusi terbaik'} sesuai aplikasi Anda."""
        
        paragraphs.append(app_para)
        
        # Paragraph 5: Why choose with transactional keywords
        why_para = f"""### Mengapa Memilih {title} dari {company}?

{keywords['transactional'][0] if keywords.get('transactional') else f'Beli {title}'} di {company} memberikan berbagai keuntungan:

• **Produk Original** - {keywords['brand'][2] if len(keywords.get('brand', [])) > 2 else f'{brand} asli'} dengan garansi resmi
• **Harga Kompetitif** - {keywords['transactional'][1] if len(keywords.get('transactional', [])) > 1 else f'Harga {brand}'} terbaik dengan berbagai pilihan pembayaran
• **Support Profesional** - Tim teknis berpengalaman siap memberikan {keywords['lsi'][3] if len(keywords.get('lsi', [])) > 3 else 'konsultasi'} dan training
• **Layanan Purna Jual** - {keywords['transactional'][2] if len(keywords.get('transactional', [])) > 2 else 'Garansi resmi'} dan maintenance berkala
• **Pengiriman Cepat** - {keywords['transactional'][3] if len(keywords.get('transactional', [])) > 3 else 'Gratis ongkir'} ke seluruh Indonesia

{tagline if tagline else f'{company} - Partner terpercaya untuk solusi {industries[0] if industries else "laboratorium"} Anda.'}"""
        
        paragraphs.append(why_para)
        
        # Paragraph 6: Strong CTA with all keywords
        cta_para = f"""### Dapatkan {title} Sekarang!

Jangan lewatkan kesempatan untuk meningkatkan kualitas {keywords['local'][0] if keywords.get('local') else f'{industries[0]} Anda'} dengan {keywords['brand'][3] if len(keywords.get('brand', [])) > 3 else title}. {keywords['question'][0] if keywords.get('question') else f'Apa keunggulan {title}'}? Tim {company} siap menjawab semua pertanyaan Anda.

**Hubungi Kami Sekarang:**
📧 **Email**: {email}
📱 **WhatsApp**: <a href="{wa_url}">Klik di sini untuk konsultasi langsung</a>
🌐 **Website**: {website if website else company}

{keywords['transactional'][4] if len(keywords.get('transactional', [])) > 4 else 'Promo spesial'} tersedia untuk pembelian bulan ini! Segera hubungi kami untuk mendapatkan penawaran terbaik {keywords['long_tail'][3] if len(keywords.get('long_tail', [])) > 3 else f'{title} berkualitas'}. 

{company} - {keywords['local'][1] if len(keywords.get('local', [])) > 1 else 'Distributor resmi'} {brand} di Indonesia. Kepuasan pelanggan adalah prioritas kami!"""
        
        paragraphs.append(cta_para)
        
        return "\n\n".join(paragraphs)
    
    def _generate_bullet_points(self, features: List[str], tech_specs: List[str], value_props: List[str]) -> List[str]:
        """Generate bullet points from available data"""
        bullets = []
        
        # Add features
        for feat in features[:2]:
            bullets.append(feat)
        
        # Add tech specs
        for spec in tech_specs[:2]:
            bullets.append(f"Spesifikasi: {spec}")
        
        # Add value prop
        if value_props:
            bullets.append(value_props[0])
        
        # Ensure 5 bullets
        while len(bullets) < 5:
            default_bullets = [
                "Garansi resmi dan layanan purna jual terpercaya",
                "Dukungan teknis profesional 24/7",
                "Harga kompetitif dengan kualitas terjamin",
                "Pengiriman cepat ke seluruh Indonesia",
                "Training dan konsultasi gratis"
            ]
            if len(bullets) < 5:
                bullets.append(default_bullets[len(bullets)])
        
        return bullets[:5]
    
    def _generate_faq(self, title: str, features: List[str], tech_specs: List[str], 
                     company: str, email: str, wa_url: str) -> List[Dict[str, str]]:
        """Generate problem-solution FAQ focused on real use cases in different fields."""
        faq: List[Dict[str, str]] = []

        main_feature = features[0] if features else "fitur utama"
        main_spec = tech_specs[0] if tech_specs else "spesifikasi utama"

        # 1. Operational problem
        faq.append({
            "q": f"Masalah apa yang sering muncul dalam operasional harian dan bisa diselesaikan dengan {title}?",
            "a": (
                f"Banyak pengguna menghadapi masalah proses kerja yang lambat, hasil pengukuran yang tidak konsisten, "
                f"atau sering melakukan pengecekan ulang secara manual. {title} membantu menyelesaikan masalah ini "
                f"dengan {main_feature} sehingga proses kerja menjadi lebih stabil dan dapat diprediksi."
            )
        })

        # 2. Quality / accuracy issue
        faq.append({
            "q": f"Bagaimana {title} membantu mengatasi masalah akurasi dan kualitas data di laboratorium atau lini produksi?",
            "a": (
                f"Di banyak laboratorium dan industri, deviasi hasil ukur dan ketidakstabilan data sering menjadi sumber "
                f"masalah. Dengan {main_spec}, {title} mendukung pengukuran yang lebih terkontrol sehingga tim QA/QC "
                f"lebih mudah menjaga konsistensi kualitas dan mengurangi risiko produk tidak sesuai spesifikasi."
            )
        })

        # 3. Compliance / dokumentasi
        faq.append({
            "q": f"Apa saja tantangan terkait dokumentasi, pelaporan, atau compliance yang bisa dibantu oleh {title}?",
            "a": (
                f"Perusahaan sering kesulitan menyiapkan laporan yang rapi untuk audit internal maupun eksternal. "
                f"{title} membantu dengan fitur yang memudahkan pencatatan dan penelusuran data sehingga proses "
                f"pelaporan ke standar atau regulasi berjalan lebih tertata."
            )
        })

        # 4. Efisiensi waktu & biaya
        faq.append({
            "q": f"Bagaimana {title} bisa meningkatkan efisiensi waktu dan biaya di berbagai departemen?",
            "a": (
                f"Dengan mengurangi langkah manual dan meminimalkan error, {title} membantu mempercepat workflow "
                f"di laboratorium, produksi, maupun kegiatan riset. Hal ini berdampak langsung pada penghematan waktu "
                f"operator dan penurunan biaya rework atau pengulangan pengujian."
            )
        })

        # 5. Use case lintas sektor
        faq.append({
            "q": f"Dalam kasus apa saja {title} terbukti efektif sebagai solusi dibanding metode lama?",
            "a": (
                f"{title} banyak digunakan di berbagai sektor seperti laboratorium pengujian, pabrik manufaktur, dan "
                f"institusi pendidikan. Dibanding metode manual atau alat generasi lama, {title} menawarkan proses kerja "
                f"yang lebih ringkas, hasil yang lebih mudah dianalisis, serta dukungan purna jual dari {company} "
                f"yang memudahkan implementasi di lapangan. Untuk diskusi kasus spesifik, Anda bisa menghubungi tim kami "
                f"via WhatsApp: {wa_url} atau email: {email}."
            )
        })

        return faq


class AdvancedContentGenerator:
    """Main content generator with enhanced features"""
    
    def __init__(self):
        self.config_manager = ConfigManager()
        self.session_id = str(uuid.uuid4())[:8]
        self.start_time = time.time()
        
        self.setup_session()
    
    def setup_session(self):
        """Setup session with config and logging"""
        self.config = self.config_manager.load_config()
        if not self.config:
            raise Exception("Failed to load configuration")
        
        self.ensure_directories()
        self.setup_logging()
        
        # Initialize components
        self.data_analyzer = DataAnalyzer(self.logger)
        self.seo_generator = None
        self.ai_generator = None
        
        # Session variables
        self.data_mapping = {}
        self.progress_file = f"temp/progress_{self.session_id}.json"
        self.output_file = ""
        
        # Processing settings
        self.processing_settings = self.config.get('processing_settings', {})
        self.content_settings = self.config.get('content_settings', {})
        
        # Statistics
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'api_calls': 0,
            'fallback_used': 0,
            'processing_time': 0,
            'keywords_generated': 0,
            'content_quality_score': 0
        }
        # Base publication datetime (DD/MM/YYYY HH:MM)
        # Start: 08/02/2025 10:00, each product +1 hour
        self.publication_base_time = datetime(2025, 2, 8, 10, 0)
    
    def ensure_directories(self):
        """Ensure required directories exist"""
        directories = [
            self.config['preferences'].get('output_directory', 'outputs'),
            self.config['preferences'].get('log_directory', 'logs'), 
            self.config['preferences'].get('temp_directory', 'temp')
        ]
        
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
    
    def setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = self.config['preferences'].get('log_directory', 'logs')
        log_file = f"{log_dir}/content_generator_{self.session_id}.log"
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - SESSION_%(session_id)s - %(levelname)s - %(message)s'
        )
        
        # File handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        
        # Setup logger
        self.logger = logging.getLogger(f'ContentGen_{self.session_id}')
        self.logger.setLevel(logging.DEBUG if self.config['preferences'].get('debug_mode') else logging.INFO)
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # Add session_id to log records
        old_factory = logging.getLogRecordFactory()
        def record_factory(*args, **kwargs):
            record = old_factory(*args, **kwargs)
            record.session_id = self.session_id
            return record
        logging.setLogRecordFactory(record_factory)
        
        self.logger.info(f"🚀 Session {self.session_id} initialized")
    
    def get_user_config(self):
        """Get user configuration"""
        print("="*70)
        print(f"🚀 ADVANCED AI CONTENT GENERATOR V2.0 - SESSION {self.session_id}")
        print("="*70)
        
        # 1. Company Profile
        self.company_profile = self.config_manager.get_company_profile(self.config)
        
        # 2. AI Provider
        self.ai_provider, self.ai_config = self.config_manager.setup_ai_provider(self.config)
        
        # 3. Language
        current_lang = self.config['preferences'].get('default_language', 'id')
        print(f"\n🌐 BAHASA KONTEN (current: {'Indonesian' if current_lang == 'id' else 'English'}):")
        print("1. Bahasa Indonesia")
        print("2. English")
        print("3. Gunakan setting default")
        
        lang_choice = input("Pilihan (1-3): ").strip()
        if lang_choice == '1':
            self.language = 'id'
        elif lang_choice == '2':
            self.language = 'en'
        else:
            self.language = current_lang
        
        # Initialize generators
        self.seo_generator = SEOKeywordGenerator(self.language)
        self.ai_generator = AIContentGenerator(
            self.config, 
            self.company_profile, 
            self.language,
            self.logger
        )
        
        # 4. Processing Mode
        if self.ai_provider == 'deepseek':
            print(f"\n⚡ PROCESSING MODE:")
            print("1. Sequential (Stable, 15-30 products/min)")
            print("2. Concurrent (Fast, 100-200 products/min)")
            print("3. Hybrid (Balanced, 50-100 products/min)")
            
            mode_choice = input("Pilihan (1-3): ").strip()
            
            if mode_choice == '2':
                self.processing_mode = 'concurrent'
                self.setup_concurrent_settings()
            elif mode_choice == '3':
                self.processing_mode = 'hybrid'
                self.setup_hybrid_settings()
            else:
                self.processing_mode = 'sequential'
        else:
            self.processing_mode = 'sequential'
            print(f"📝 Using sequential mode for {self.ai_provider}")
        
        # 5. Advanced Options
        print(f"\n⚙️  ADVANCED OPTIONS:")
        print("1. Enable auto-detection (AI column mapping)")
        print("2. Save API responses (for debugging)")
        print("3. Enable strict content validation")
        print("4. Skip (use defaults)")
        
        adv_choice = input("Pilihan (1-4): ").strip()
        if adv_choice == '1':
            self.config['preferences']['enable_auto_detection'] = True
        elif adv_choice == '2':
            self.config['preferences']['save_api_responses'] = True
        elif adv_choice == '3':
            self.enable_content_validation = True
        
        # 6. File Input
        self.input_file = input("\n📁 FILE EXCEL INPUT: ").strip()
        
        # 7. Generate output filename
        self.generate_output_filename()
        
        print(f"\n📋 CONFIGURATION SUMMARY:")
        print(f"   Session ID: {self.session_id}")
        print(f"   Company: {self.company_profile['company_name']}")
        print(f"   AI Provider: {self.ai_provider}")
        print(f"   Language: {'Indonesian' if self.language == 'id' else 'English'}")
        print(f"   Processing Mode: {self.processing_mode.upper()}")
        print(f"   Input: {self.input_file}")
        print(f"   Output: {self.output_file}")
    
    def setup_concurrent_settings(self):
        """Setup concurrent processing settings"""
        print(f"\n⚡ CONCURRENT SETTINGS:")
        print("1. Conservative (20 concurrent)")
        print("2. Balanced (50 concurrent)")
        print("3. Aggressive (100 concurrent)")
        print("4. Custom")
        
        preset_choice = input("Pilihan (1-4): ").strip()
        
        if preset_choice == '1':
            self.processing_settings['concurrent_limit'] = 20
            self.processing_settings['request_delay'] = 0.2
            self.processing_settings['semaphore_limit'] = 10
        elif preset_choice == '2':
            self.processing_settings['concurrent_limit'] = 50
            self.processing_settings['request_delay'] = 0.1
            self.processing_settings['semaphore_limit'] = 20
        elif preset_choice == '3':
            self.processing_settings['concurrent_limit'] = 100
            self.processing_settings['request_delay'] = 0.05
            self.processing_settings['semaphore_limit'] = 40
        else:
            self.processing_settings['concurrent_limit'] = int(input("Max concurrent [50]: ") or "50")
            self.processing_settings['request_delay'] = float(input("Delay (seconds) [0.1]: ") or "0.1")
            self.processing_settings['semaphore_limit'] = int(input("Semaphore limit [20]: ") or "20")
    
    def setup_hybrid_settings(self):
        """Setup hybrid processing settings"""
        self.processing_settings['batch_size'] = 10
        self.processing_settings['concurrent_limit'] = 30
        self.processing_settings['request_delay'] = 0.15
        self.processing_settings['semaphore_limit'] = 15
    
    def generate_output_filename(self):
        """Generate output filename with metadata"""
        output_dir = self.config['preferences'].get('output_directory', 'outputs')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = Path(self.input_file).stem if self.input_file else "products"
        
        # Include processing info in filename
        mode_suffix = self.processing_mode[:3].upper()
        provider_suffix = self.ai_provider[:2].upper()
        
        self.output_file = f"{output_dir}/seo_content_{base_name}_{mode_suffix}_{provider_suffix}_{self.session_id}_{timestamp}.xlsx"
    
    def analyze_data_structure(self, df: pd.DataFrame) -> Dict:
        """Analyze data structure with AI auto-detection"""
        print("\n" + "="*70)
        print("🔍 DATA STRUCTURE ANALYSIS")
        print("="*70)
        
        # Show data preview
        print(f"\n📊 Data Preview:")
        print(f"   Rows: {len(df)}")
        print(f"   Columns: {len(df.columns)}")
        print(f"\n   Column Names: {', '.join(df.columns[:10])}")
        if len(df.columns) > 10:
            print(f"   ... and {len(df.columns) - 10} more columns")
        
        # Auto-detection option
        use_auto = self.config['preferences'].get('enable_auto_detection', True)
        
        if use_auto:
            print("\n🤖 Running AI-powered column auto-detection...")
            
            # Try auto-detection
            ai_caller = self.call_ai_api if hasattr(self, 'call_ai_api') else None
            auto_mapping = self.data_analyzer.auto_detect_mapping(df, ai_caller)
            
            if auto_mapping:
                print("\n✅ Auto-detection results:")
                for field, config in auto_mapping.items():
                    if config:
                        print(f"   {field}: {config['suggested_column']} (confidence: {config['confidence']}%)")
                    else:
                        print(f"   {field}: Not found")
                
                # Check if critical fields are missing
                critical_missing = []
                if not auto_mapping.get('specification'):
                    critical_missing.append('specification')
                if not auto_mapping.get('description'):
                    critical_missing.append('description')
                
                if critical_missing:
                    print(f"\n⚠️  WARNING: Critical fields missing: {', '.join(critical_missing)}")
                    print("This may result in lower quality content generation.")
                
                use_auto_result = input("\n✅ Use auto-detected mapping? (y/n): ").lower()
                if use_auto_result == 'y':
                    return auto_mapping
        
        # Manual mapping
        print("\n📝 Manual column mapping:")
        return self.manual_column_mapping(df)
    
    def manual_column_mapping(self, df: pd.DataFrame) -> Dict:
        """Manual column mapping interface"""
        columns = df.columns.tolist()
        
        print("\nAvailable columns:")
        for i, col in enumerate(columns, 1):
            # Show sample data
            sample_data = df[col].dropna().iloc[0] if not df[col].empty else "N/A"
            sample_str = str(sample_data)[:100] + "..." if len(str(sample_data)) > 100 else str(sample_data)
            print(f"{i:2d}. {col:30s} | {sample_str}")
        
        mapping = {}
        target_fields = ['title', 'brand', 'description', 'specification', 'accessories', 'category']
        
        for field in target_fields:
            print(f"\n📌 Select column for '{field.upper()}':")
            print("   0 = Skip/Not available")
            print(f"   1-{len(columns)} = Column number")
            
            # Show hint for important fields
            if field == 'specification':
                print("   💡 HINT: Look for columns with JSON data or technical details")
            elif field == 'description':
                print("   💡 HINT: This should contain product features and details")
            
            while True:
                choice = input(f"Choice for {field}: ").strip()
                
                if choice == '0':
                    mapping[field] = None
                    break
                else:
                    try:
                        idx = int(choice) - 1
                        if 0 <= idx < len(columns):
                            mapping[field] = {
                                'suggested_column': columns[idx],
                                'confidence': 100,
                                'extraction_method': 'manual',
                                'content_analysis': self.data_analyzer.analyze_content_pattern(df[columns[idx]])
                            }
                            break
                        else:
                            print("❌ Invalid choice!")
                    except ValueError:
                        print("❌ Please enter a number!")
        
        return mapping
    
    def validate_config(self):
        """Validate configuration and data"""
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"File {self.input_file} not found!")
        
        try:
            # Load data
            df = pd.read_excel(self.input_file)
            self.logger.info(f"✅ Data loaded: {len(df)} rows, {len(df.columns)} columns")
            
            # Analyze structure
            self.data_mapping = self.analyze_data_structure(df)
            
            # Validate mapping
            valid_mappings = sum(1 for v in self.data_mapping.values() if v is not None)
            if valid_mappings < 2:
                raise ValueError("At least 2 fields must be mapped (title and brand recommended)")
            
            # Warn about missing critical fields
            if not self.data_mapping.get('specification'):
                self.logger.warning("⚠️  No specification field mapped - content quality may be reduced")
            if not self.data_mapping.get('description'):
                self.logger.warning("⚠️  No description field mapped - content quality may be reduced")
            
            self.logger.info(f"✅ Data mapping configured: {valid_mappings} fields mapped")
            
            # Test API connection
            if not self.test_api_connection():
                raise Exception("API connection failed")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Validation failed: {str(e)}")
            raise
    
    def test_api_connection(self):
        """Test API connection with retry"""
        test_prompt = "Reply with: OK"
        
        for attempt in range(3):
            try:
                response = self.call_ai_api(test_prompt)
                if response:
                    self.logger.info("✅ API connection verified")
                    return True
            except Exception as e:
                self.logger.warning(f"API test attempt {attempt + 1} failed: {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
        
        return False
    
    def call_ai_api(self, prompt: str, max_retries: int = None) -> str:
        """Call AI API with enhanced error handling"""
        if max_retries is None:
            max_retries = self.ai_config.get('max_retries', 3)
        
        self.stats['api_calls'] += 1
        
        for attempt in range(max_retries):
            try:
                if self.ai_provider == 'deepseek':
                    response = self._call_deepseek(prompt)
                elif self.ai_provider == 'openai':
                    response = self._call_openai(prompt)
                elif self.ai_provider == 'gemini':
                    response = self._call_gemini(prompt)
                else:
                    raise ValueError(f"Unknown provider: {self.ai_provider}")
                
                if response:
                    return response
                    
            except requests.exceptions.Timeout:
                self.logger.warning(f"Timeout on attempt {attempt + 1}")
            except requests.exceptions.RequestException as e:
                self.logger.warning(f"Request error on attempt {attempt + 1}: {e}")
            except Exception as e:
                self.logger.error(f"Unexpected error on attempt {attempt + 1}: {e}")
            
            if attempt < max_retries - 1:
                delay = min(2 ** attempt, 10)
                time.sleep(delay)
        
        raise Exception(f"API call failed after {max_retries} attempts")
    
    def _call_deepseek(self, prompt: str) -> str:
        """Call Deepseek API"""
        headers = {
            'Authorization': f'Bearer {self.ai_config["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': self.ai_config['model'],
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': self.ai_config.get('temperature', 0.7)
        }
        
        timeout = self.ai_config.get('timeout', 300)
        response = requests.post(
            self.ai_config['endpoint'],
            headers=headers,
            json=data,
            timeout=timeout
        )
        
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    
    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API"""
        headers = {
            'Authorization': f'Bearer {self.ai_config["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': self.ai_config['model'],
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': self.ai_config.get('temperature', 0.7)
        }
        
        timeout = self.ai_config.get('timeout', 90)
        response = requests.post(
            self.ai_config['endpoint'],
            headers=headers,
            json=data,
            timeout=timeout
        )
        
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    
    def _call_gemini(self, prompt: str) -> str:
        """Call Gemini API"""
        api_key = self.ai_config['api_key']
        url = f"{self.ai_config['endpoint']}?key={api_key}"
        
        headers = {
            'Content-Type': 'application/json'
        }
        
        data = {
            'contents': [{
                'parts': [{
                    'text': prompt
                }]
            }],
            'generationConfig': {
                'temperature': self.ai_config.get('temperature', 0.7),
                'topK': 1,
                'topP': 1,
                'maxOutputTokens': 2048,
            }
        }
        
        timeout = self.ai_config.get('timeout', 90)
        response = requests.post(
            url,
            headers=headers,
            json=data,
            timeout=timeout
        )
        
        response.raise_for_status()
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text']
    
    async def call_ai_api_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """Async AI API call"""
        self.stats['api_calls'] += 1
        
        if self.ai_provider == 'deepseek':
            return await self._call_deepseek_async(session, prompt)
        elif self.ai_provider == 'openai':
            return await self._call_openai_async(session, prompt)
        elif self.ai_provider == 'gemini':
            return await self._call_gemini_async(session, prompt)
        else:
            raise ValueError(f"Unknown provider: {self.ai_provider}")
    
    async def _call_deepseek_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """Async Deepseek API call"""
        headers = {
            'Authorization': f'Bearer {self.ai_config["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': self.ai_config['model'],
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': self.ai_config.get('temperature', 0.7)
        }
        
        timeout = aiohttp.ClientTimeout(total=self.ai_config.get('timeout', 300))
        
        async with session.post(
            self.ai_config['endpoint'],
            headers=headers,
            json=data,
            timeout=timeout
        ) as response:
            if response.status != 200:
                text = await response.text()
                raise Exception(f"API error {response.status}: {text}")
            
            result = await response.json()
            return result['choices'][0]['message']['content']
    
    async def _call_openai_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """Async OpenAI API call"""
        headers = {
            'Authorization': f'Bearer {self.ai_config["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': self.ai_config['model'],
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': self.ai_config.get('temperature', 0.7)
        }
        
        timeout = aiohttp.ClientTimeout(total=self.ai_config.get('timeout', 90))
        
        async with session.post(
            self.ai_config['endpoint'],
            headers=headers,
            json=data,
            timeout=timeout
        ) as response:
            if response.status != 200:
                text = await response.text()
                raise Exception(f"API error {response.status}: {text}")
            
            result = await response.json()
            return result['choices'][0]['message']['content']
    
    async def _call_gemini_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """Async Gemini API call"""
        api_key = self.ai_config['api_key']
        url = f"{self.ai_config['endpoint']}?key={api_key}"
        
        headers = {
            'Content-Type': 'application/json'
        }
        
        data = {
            'contents': [{
                'parts': [{
                    'text': prompt
                }]
            }],
            'generationConfig': {
                'temperature': self.ai_config.get('temperature', 0.7),
                'topK': 1,
                'topP': 1,
                'maxOutputTokens': 2048,
            }
        }
        
        timeout = aiohttp.ClientTimeout(total=self.ai_config.get('timeout', 90))
        
        async with session.post(
            url,
            headers=headers,
            json=data,
            timeout=timeout
        ) as response:
            if response.status != 200:
                text = await response.text()
                raise Exception(f"API error {response.status}: {text}")
            
            result = await response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
    

    def extract_product_data(self, row: pd.Series) -> Dict:
        """Extract product data using mapping + direct image_url column."""
        product_data: Dict[str, Any] = {}

        for field, config in self.data_mapping.items():
            if config is None:
                product_data[field] = ""
                continue

            column = config['suggested_column']

            if column not in row.index:
                product_data[field] = ""
                continue

            value = row[column]

            # Handle different data types
            if pd.isna(value):
                product_data[field] = ""
            elif isinstance(value, (int, float)):
                product_data[field] = str(value)
            else:
                product_data[field] = str(value).strip()

        # Ensure image_url is read directly from dataframe if present
        if "image_url" not in product_data:
            if "image_url" in row.index:
                value = row["image_url"]
                if pd.isna(value):
                    product_data["image_url"] = ""
                elif isinstance(value, (int, float)):
                    product_data["image_url"] = str(value)
                else:
                    product_data["image_url"] = str(value).strip()
            else:
                product_data["image_url"] = ""

        return product_data


    def process_single_product(self, row: pd.Series, row_index: int) -> Tuple[Dict, Dict, Dict, Dict]:
        """Process single product with AI generation and SEO keywords"""
        product_data = self.extract_product_data(row)
        
        brand = product_data.get('brand', 'Unknown')
        title = product_data.get('title', 'Unknown')[:50]
        
        self.logger.info(f"Processing row {row_index + 1}: {brand} - {title}...")
        
        # Step 1: Generate SEO Keywords
        keywords = self.seo_generator.generate_keywords(product_data, brand)
        self.stats['keywords_generated'] += sum(len(v) for v in keywords.values())
        self.logger.info(f"  ✅ Generated {sum(len(v) for v in keywords.values())} keywords")
        
        # Step 2: AI Analysis
        analysis_data = None
        try:
            analysis_prompt = self.ai_generator.create_analysis_prompt(product_data)
            analysis_response = self.call_ai_api(analysis_prompt)
            analysis_data = self.ai_generator.extract_json_from_response(analysis_response)
            
            if analysis_data:
                self.logger.info(f"  ✅ Analysis successful")
            else:
                self.logger.warning(f"  ⚠️ Analysis parsing failed")
                
        except Exception as e:
            self.logger.warning(f"  ⚠️ Analysis error: {str(e)}")
        
        # Fallback analysis if needed
        if not analysis_data:
            analysis_data = self.create_comprehensive_analysis(product_data, keywords)
            self.stats['fallback_used'] += 1
        
        # Step 3: Content Generation
        content_data = None
        try:
            content_prompt = self.ai_generator.create_content_prompt(product_data, analysis_data, keywords)
            content_response = self.call_ai_api(content_prompt)
            content_data = self.ai_generator.extract_json_from_response(content_response)
            
            if content_data:
                self.logger.info(f"  ✅ Content generation successful")
                
                # Validate content
                if hasattr(self, 'enable_content_validation'):
                    content_data = self.validate_content(content_data, keywords)
            else:
                self.logger.warning(f"  ⚠️ Content parsing failed")
                
        except Exception as e:
            self.logger.warning(f"  ⚠️ Content error: {str(e)}")
        
        # Fallback content if needed
        if not content_data:
            content_data = self.ai_generator.create_comprehensive_content(product_data, analysis_data, keywords)
            self.stats['fallback_used'] += 1
        
        return product_data, analysis_data, content_data, keywords
    
    def create_comprehensive_analysis(self, product_data: Dict, keywords: Dict) -> Dict:
        """Create comprehensive fallback analysis"""
        title = product_data.get('title', 'Product')
        brand = product_data.get('brand', 'Brand')
        category = product_data.get('category', 'General')
        description = product_data.get('description', '')
        specification = product_data.get('specification', '')
        
        # Extract features from description and specs
        features = self.extract_features_from_text(description, specification)
        
        # Determine industries
        industries = self.determine_target_industries(title, category, description)
        
        # Extract technical specs
        tech_specs = self.extract_technical_specs(specification)
        
        # Determine applications
        applications = self.extract_applications(description, category)
        
        # Generate value propositions
        value_props = self.generate_value_propositions(features, tech_specs, brand)
        
        return {
            'title_enhanced': f"{brand} {title} - {features[0] if features else 'Professional Solution'}",
            'category_specific': category,
            'target_industries': industries,
            'unique_features': features[:5],
            'technical_specifications': tech_specs[:5],
            'applications': applications[:3],
            'value_propositions': value_props[:3],
            'competitive_advantages': [
                f"Original {brand} product with warranty",
                "Professional support and training",
                "Competitive pricing with flexible payment"
            ]
        }
    
    def extract_features_from_text(self, description: str, specification: str) -> List[str]:
        """Extract features from description and specification"""
        features = []
        
        # From description - look for bullet points
        if description:
            bullet_features = re.findall(r'[•·]\s*([^•·\n]+)', description)
            features.extend([f.strip() for f in bullet_features])
            
            # Look for feature indicators
            feature_sentences = re.findall(r'(?:features?|equipped with|includes?|offers?|provides?)[:\s]+([^.]+)', 
                                         description, re.IGNORECASE)
            features.extend([f.strip() for f in feature_sentences])
        
        # From specification
        if specification and specification.strip().startswith('{'):
            try:
                spec_dict = json.loads(specification)
                # Extract key features from spec
                if 'features' in spec_dict:
                    if isinstance(spec_dict['features'], list):
                        features.extend(spec_dict['features'])
                
                # Look for specific important specs
                important_specs = ['display', 'accuracy', 'memory', 'interface', 'calibration']
                for spec in important_specs:
                    value = self.find_in_dict(spec_dict, spec)
                    if value:
                        features.append(f"{spec}: {value}")
                        
            except:
                pass
        
        # Remove duplicates and clean
        seen = set()
        unique_features = []
        for f in features:
            f_clean = f.strip()
            if f_clean and f_clean.lower() not in seen and len(f_clean) > 10:
                seen.add(f_clean.lower())
                unique_features.append(f_clean)
        
        return unique_features[:10]
    
    def find_in_dict(self, d: Dict, key: str) -> Optional[str]:
        """Recursively find key in nested dictionary"""
        key_lower = key.lower()
        
        for k, v in d.items():
            if key_lower in k.lower():
                return str(v)
            elif isinstance(v, dict):
                result = self.find_in_dict(v, key)
                if result:
                    return result
        
        return None
    
    def determine_target_industries(self, title: str, category: str, description: str) -> List[str]:
        """Determine target industries from product info"""
        industries = []
        
        # Industry keywords mapping
        industry_map = {
            'laboratory': ['lab', 'research', 'analysis', 'testing'],
            'healthcare': ['medical', 'hospital', 'clinic', 'health'],
            'education': ['university', 'school', 'training', 'academic'],
            'manufacturing': ['factory', 'production', 'industrial', 'plant'],
            'environmental': ['environment', 'water', 'air', 'pollution'],
            'food & beverage': ['food', 'beverage', 'quality', 'haccp'],
            'pharmaceutical': ['pharma', 'drug', 'medicine', 'gmp'],
            'petrochemical': ['oil', 'gas', 'petroleum', 'chemical']
        }
        
        # Check all text
        all_text = f"{title} {category} {description}".lower()
        
        for industry, keywords in industry_map.items():
            if any(kw in all_text for kw in keywords):
                industries.append(industry)
        
        # Default industries if none found
        if not industries:
            if 'meter' in all_text or 'analyzer' in all_text:
                industries = ['laboratory', 'quality control', 'research']
            else:
                industries = ['industrial', 'commercial', 'professional']
        
        return industries[:4]
    
    def extract_technical_specs(self, specification: str) -> List[str]:
        """Extract technical specifications"""
        tech_specs = []
        
        if not specification:
            return []
        
        # If JSON format
        if specification.strip().startswith('{'):
            try:
                spec_dict = json.loads(specification)
                
                # Priority specifications
                priority_specs = [
                    'accuracy', 'range', 'resolution', 'display', 'memory',
                    'interface', 'power', 'dimensions', 'weight', 'temperature'
                ]
                
                for spec in priority_specs:
                    value = self.find_in_dict(spec_dict, spec)
                    if value:
                        tech_specs.append(f"{spec.capitalize()}: {value}")
                
            except:
                pass
        
        # Extract from text format
        else:
            # Pattern: "key: value" or "key = value"
            spec_patterns = re.findall(r'(\w+)[\s:=]+([^,\n]+)', specification)
            for key, value in spec_patterns[:10]:
                tech_specs.append(f"{key}: {value.strip()}")
        
        return tech_specs[:8]
    
    def extract_applications(self, description: str, category: str) -> List[str]:
        """Extract applications from description"""
        applications = []
        
        # Application keywords
        app_keywords = [
            'used for', 'suitable for', 'ideal for', 'designed for',
            'applications include', 'dapat digunakan', 'cocok untuk'
        ]
        
        desc_lower = description.lower()
        
        for keyword in app_keywords:
            if keyword in desc_lower:
                # Extract the sentence containing the keyword
                sentences = description.split('.')
                for sent in sentences:
                    if keyword in sent.lower():
                        # Extract the application part
                        app_part = sent.split(keyword)[-1].strip()
                        applications.append(app_part.split('.')[0].strip())
        
        # Category-based default applications
        if not applications:
            cat_lower = category.lower()
            if 'oxygen' in cat_lower or 'do' in cat_lower:
                applications = [
                    'Water quality monitoring',
                    'Wastewater treatment analysis',
                    'Aquaculture management'
                ]
            elif 'conductivity' in cat_lower or 'salinity' in cat_lower:
                applications = [
                    'Pure water testing',
                    'Seawater analysis',
                    'Industrial process control'
                ]
            else:
                applications = [
                    'Laboratory testing',
                    'Quality control',
                    'Research and development'
                ]
        
        return applications[:5]
    
    def generate_value_propositions(self, features: List[str], tech_specs: List[str], brand: str) -> List[str]:
        """Generate value propositions based on features"""
        value_props = []
        
        # Based on features
        if any('accuracy' in f.lower() or 'precise' in f.lower() for f in features):
            value_props.append("High precision measurements for reliable results")
        
        if any('display' in f.lower() or 'lcd' in f.lower() or 'tft' in f.lower() for f in features):
            value_props.append("Clear visual display for easy monitoring")
        
        if any('memory' in f.lower() or 'data' in f.lower() for f in features):
            value_props.append("Data storage capability for comprehensive analysis")
        
        if any('calibrat' in f.lower() for f in features):
            value_props.append("Easy calibration for consistent accuracy")
        
        # Based on tech specs
        if any('usb' in s.lower() or 'interface' in s.lower() for s in tech_specs):
            value_props.append("Seamless data connectivity and export")
        
        # Brand-based
        value_props.append(f"Trusted {brand} quality with comprehensive warranty")
        
        # Generic but relevant
        if len(value_props) < 3:
            value_props.extend([
                "Cost-effective solution with premium features",
                "Professional support and training included",
                "Proven reliability in demanding applications"
            ])
        
        return value_props[:5]
    
    def validate_content(self, content_data: Dict, keywords: Dict) -> Dict:
        """Validate and enhance content quality"""
        # Check CTA for WhatsApp link
        cta = content_data.get('cta_text', '')
        if 'wa.me' not in cta:
            # Add WhatsApp link
            wa_url = f"https://wa.me/{self.company_profile['whatsapp_number']}"
            content_data['cta_text'] = f"{cta} Hubungi via WhatsApp: {wa_url}"
        
        # Check long description length
        long_desc = content_data.get('long_description', '')
        word_count = len(long_desc.split())
        
        if word_count < self.content_settings.get('min_long_description', 800):
            self.logger.warning(f"  ⚠️ Long description too short ({word_count} words)")
            # Content is too short, will use fallback
            return None
        
        # Check keyword integration
        keywords_found = 0
        for category, kw_list in keywords.items():
            for kw in kw_list:
                if kw.lower() in long_desc.lower():
                    keywords_found += 1
        
        keyword_density = keywords_found / word_count if word_count > 0 else 0
        
        if keyword_density < 0.01:
            self.logger.warning(f"  ⚠️ Low keyword density ({keyword_density:.3f})")
        
        # Update stats
        self.stats['content_quality_score'] += min(100, (word_count / 10) + (keywords_found * 2))
        
        return content_data
    
    async def process_single_product_async(
        self, 
        session: aiohttp.ClientSession, 
        semaphore: asyncio.Semaphore,
        row: pd.Series, 
        row_index: int
    ) -> Dict:
        """Async process single product"""
        async with semaphore:
            try:
                product_data = self.extract_product_data(row)
                brand = product_data.get('brand', 'Unknown')
                
                # Generate keywords synchronously (fast operation)
                keywords = self.seo_generator.generate_keywords(product_data, brand)
                
                # Parallel API calls for analysis
                analysis_task = self.generate_analysis_async(session, product_data)
                
                # Wait for analysis
                analysis_data = await analysis_task
                
                # Generate content based on analysis
                content_data = await self.generate_content_async(session, product_data, analysis_data, keywords)
                
                self.logger.info(f"  ✅ Row {row_index + 1} completed (async)")
                
                return {
                    'index': row_index,
                    'success': True,
                    'product_data': product_data,
                    'analysis_data': analysis_data,
                    'content_data': content_data,
                    'keywords': keywords
                }
                
            except Exception as e:
                self.logger.error(f"  ❌ Row {row_index + 1} failed: {str(e)}")
                
                # Fallback
                try:
                    product_data = self.extract_product_data(row)
                    brand = product_data.get('brand', 'Unknown')
                    keywords = self.seo_generator.generate_keywords(product_data, brand)
                    analysis_data = self.create_comprehensive_analysis(product_data, keywords)
                    content_data = self.ai_generator.create_comprehensive_content(product_data, analysis_data, keywords)
                    
                    self.stats['fallback_used'] += 1
                    
                    return {
                        'index': row_index,
                        'success': False,
                        'product_data': product_data,
                        'analysis_data': analysis_data,
                        'content_data': content_data,
                        'keywords': keywords
                    }
                except:
                    return {
                        'index': row_index,
                        'success': False,
                        'product_data': {},
                        'analysis_data': {},
                        'content_data': {},
                        'keywords': {}
                    }
    
    async def generate_analysis_async(self, session: aiohttp.ClientSession, product_data: Dict) -> Dict:
        """Generate analysis asynchronously"""
        try:
            prompt = self.ai_generator.create_analysis_prompt(product_data)
            response = await self.call_ai_api_async(session, prompt)
            analysis = self.ai_generator.extract_json_from_response(response)
            
            if analysis:
                return analysis
        except Exception as e:
            self.logger.warning(f"Analysis async error: {e}")
        
        # Fallback
        brand = product_data.get('brand', 'Unknown')
        keywords = self.seo_generator.generate_keywords(product_data, brand)
        return self.create_comprehensive_analysis(product_data, keywords)
    
    async def generate_content_async(self, session: aiohttp.ClientSession, 
                                   product_data: Dict, analysis_data: Dict, keywords: Dict) -> Dict:
        """Generate content asynchronously"""
        try:
            prompt = self.ai_generator.create_content_prompt(product_data, analysis_data, keywords)
            response = await self.call_ai_api_async(session, prompt)
            content = self.ai_generator.extract_json_from_response(response)
            
            if content:
                # Validate content
                if hasattr(self, 'enable_content_validation'):
                    validated = self.validate_content(content, keywords)
                    if validated:
                        return validated
                else:
                    return content
        except Exception as e:
            self.logger.warning(f"Content async error: {e}")
        
        return self.ai_generator.create_comprehensive_content(product_data, analysis_data, keywords)
    


    
    def sanitize_html_text(self, text: str) -> str:
        """Sanitize text for HTML output so special symbols are not turned into '?'.

        WordPress / MySQL kadang tidak menyimpan karakter tertentu seperti ±, °, µ dengan baik.
        Kita ubah ke bentuk ASCII yang lebih aman sebelum disimpan.
        """
        if text is None:
            return ""
        s = str(text)

        # Basic replacements for common technical symbols
        replacements = {
            "±": "+/-",
            "℃": " C",
            "°C": " C",
            "°F": " F",
            "°": "",
            "µ": "u",
            "μ": "u",
            "Ω": " Ohm",
            "×": "x",
            "–": "-",
            "—": "-",
            "·": ".",
            "•": "-",
            "≤": "<=",
            "≥": ">=",
            "®": "",
            "™": "",
            "²": "^2",
            "³": "^3",
        }
        for old, new in replacements.items():
            s = s.replace(old, new)

        # Remove remaining non-printable / problematic characters
        cleaned_chars = []
        for ch in s:
            code = ord(ch)
            # keep tab/newline/carriage return
            if code in (9, 10, 13):
                cleaned_chars.append(ch)
            # keep standard printable ASCII
            elif 32 <= code <= 126:
                cleaned_chars.append(ch)
            else:
                # drop other characters that might become '?'
                continue

        return "".join(cleaned_chars).strip()

    def clean_rich_text(self, text: str) -> str:
        """Clean markdown-style formatting and sanitize text for HTML/WordPress output.

        - Menghapus bold markdown (**...**)
        - Mengubah link markdown [teks](url) menjadi <a href="url">teks</a>
        - Menjalankan sanitize_html_text agar karakter spesial tidak menjadi '?'
        """
        if text is None:
            return ""
        s = str(text)
        # Hilangkan bold markdown
        s = s.replace("**", "")
        # Konversi markdown link ke HTML anchor
        s = self.convert_markdown_links_to_html(s)
        # Normalisasi line break
        s = s.replace("\r\n", "\n")
        return self.sanitize_html_text(s)

    def convert_markdown_links_to_html(self, text: str) -> str:
        """Convert markdown links [text](url) menjadi <a href="url">text</a>."""
        if not text:
            return ""
        pattern = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

        def _repl(match):
            label = match.group(1).strip()
            url = match.group(2).strip()
            return f'<a href="{url}">{label}</a>'

        return pattern.sub(_repl, text)

    def markdown_to_html(self, text: str) -> str:
        """Convert simplified Markdown (heading & bullet) into HTML with <h1>-<h3>, <ul><li>, and <p>.

        - Baris yang diawali '# ' -> <h1>
        - '## ' -> <h2>
        - '### ' -> <h3>
        - Bullet '- ' / '* ' / '• ' -> <ul><li>..</li></ul>
        - Teks biasa digabung jadi paragraf <p>...</p>
        """
        if not text:
            return ""
        s = str(text).replace("\r\n", "\n").strip()
        lines = s.split("\n")

        html_lines = []
        in_list = False
        para_buffer = []

        def close_list():
            nonlocal in_list
            if in_list:
                html_lines.append("</ul>")
                in_list = False

        def flush_paragraph():
            nonlocal para_buffer
            if para_buffer:
                joined = " ".join(part.strip() for part in para_buffer if part.strip())
                if joined:
                    html_lines.append(f"<p>{self.sanitize_html_text(joined)}</p>")
                para_buffer = []

        bullet_re = re.compile(r"^[-*•]\s+")

        for raw_line in lines:
            line = raw_line.rstrip()
            stripped = line.strip()

            if not stripped:
                # baris kosong = akhir paragraf
                flush_paragraph()
                continue

            if stripped.startswith("### "):
                flush_paragraph()
                close_list()
                heading = stripped[4:].strip()
                html_lines.append(f"<h3>{self.sanitize_html_text(heading)}</h3>")
            elif stripped.startswith("## "):
                flush_paragraph()
                close_list()
                heading = stripped[3:].strip()
                html_lines.append(f"<h2>{self.sanitize_html_text(heading)}</h2>")
            elif stripped.startswith("# "):
                flush_paragraph()
                close_list()
                heading = stripped[2:].strip()
                html_lines.append(f"<h1>{self.sanitize_html_text(heading)}</h1>")
            elif bullet_re.match(stripped):
                # baris bullet
                flush_paragraph()
                if not in_list:
                    html_lines.append("<ul>")
                    in_list = True
                item = bullet_re.sub("", stripped).strip()
                html_lines.append(f"<li>{self.sanitize_html_text(item)}</li>")
            else:
                # teks biasa -> buffer paragraf
                close_list()
                para_buffer.append(stripped)

        # flush tersisa
        flush_paragraph()
        close_list()

        return "\n".join(html_lines)

    def normalize_whatsapp_links(self, text: str) -> str:
        """Normalize WhatsApp links so they are short, clean, and clickable HTML.

        Contoh:
        - "https://wa.me/0896....?text=Halo%20...." -> <a href="https://wa.me/0896..." ...>Hubungi kami via WhatsApp</a>
        - "https://wa.me/+62 896-2784-2222?text=..." -> anchor pendek tanpa query dan tanpa karakter %20
        - href di dalam tag <a> juga dipangkas query-nya
        """
        if not text:
            return ""

        s = str(text)

        # 1) Rapikan href di dalam tag <a ...> agar tidak menyertakan ?text= yang sangat panjang
        href_pattern = re.compile(
            r'(href=["\']https://wa\.me/)([^"\']+?)(?:\?[^"\']*)?(["\'])',
            re.IGNORECASE,
        )

        def _href_repl(match: re.Match) -> str:
            prefix, number_part, quote = match.groups()
            # buang spasi / tanda baca berlebih di nomor
            clean_number = re.sub(r"[^0-9+]", "", number_part)
            return f'{prefix}{clean_number}{quote}'

        s = href_pattern.sub(_href_repl, s)

        # 2) Ubah URL WhatsApp polos di dalam teks menjadi anchor HTML
        bare_pattern = re.compile(
            r'https://wa\.me/([+0-9][0-9 \-]*)(?:\?[^\s<"]*)?',
            re.IGNORECASE,
        )

        def _bare_repl(match: re.Match) -> str:
            number_part = match.group(1)
            clean_number = re.sub(r"[^0-9+]", "", number_part)
            return (
                f'<a href="https://wa.me/{clean_number}" '
                f'target="_blank" rel="noopener">Hubungi kami via WhatsApp</a>'
            )

        s = bare_pattern.sub(_bare_repl, s)

        # 3) Bersihkan artefak query WhatsApp yang kadang tersisa sebagai teks
        # (mis: '</a>?text=...' atau '...??text=...'). Ini bisa terjadi jika URL terautolink hanya sebagian.
        s = re.sub(r'(</a>)\?{1,2}text=[^\s<"]+', r'\1', s, flags=re.IGNORECASE)
        s = re.sub(r'(\bhttps://wa\.me/[0-9+]+)\?{1,2}text=[^\s<"]+', r'\1', s, flags=re.IGNORECASE)

        return s

    def to_wp_html_paragraphs(self, text: str) -> str:
        """Ubah teks menjadi paragraf HTML <p>...</p> yang rapi untuk WordPress.

        Fungsi ini biasanya tidak diperlukan lagi setelah markdown_to_html, namun
        tetap disediakan jika ada teks polos tanpa tag HTML sama sekali.
        """
        if not text:
            return ""

        s = str(text).replace("\r\n", "\n").strip()

        # Jika sudah mengandung <p> atau heading/list/table, anggap sudah HTML
        lowered = s.lower()
        if any(tag in lowered for tag in ("<p", "<h1", "<h2", "<h3", "<ul", "<ol", "<table", "<div")):
            return s

        paragraphs = re.split(r"\n\s*\n+", s)
        html_paragraphs = []

        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            html_paragraphs.append(f"<p>{p}</p>")

        return "\n\n".join(html_paragraphs)

    def format_description_for_wordpress(self, text: str) -> str:
        """Pipeline lengkap untuk mengubah long description menjadi HTML siap WordPress.

        Langkah:
        1. Bersihkan markdown & karakter spesial (clean_rich_text)
        2. Konversi heading & bullet Markdown menjadi struktur HTML (markdown_to_html)
        3. Deteksi & hyperlink otomatis URL mentah (auto_hyperlink_urls)
        4. Rapikan dan pendekkan semua link WhatsApp (normalize_whatsapp_links)
        5. Sisipkan CTA dengan hyperlink (inject_cta_links)
        """
        if text is None:
            return ""
        cleaned = self.clean_rich_text(text)
        html = self.markdown_to_html(cleaned)
        html = self.auto_hyperlink_urls(html)
        html = self.normalize_whatsapp_links(html)
        html = self.inject_cta_links(html)
        return html



    def auto_hyperlink_urls(self, html: str) -> str:
        """Otomatis mendeteksi URL mentah dan mengubahnya menjadi hyperlink. Khusus contact-us diubah jadi teks 'Contact Us'."""
        if not html:
            return html
        try:
            import re as _re

            def repl(match):
                url = match.group("url")
                return f'<a href="{url}" target="_blank" rel="noopener">{url}</a>'

            # Hyperlink semua URL mentah
            html2 = _re.sub(r'(?P<url>https?://[^\s<]+)', repl, html)

            # Khusus contact-us: ganti teks anchor menjadi 'Contact Us'
            contact_variants = [
                "https://uji.co.id/contact-us/",
                "https://uji.co.id/contact-us"
            ]
            for u in contact_variants:
                html2 = html2.replace(
                    f'<a href="{u}" target="_blank" rel="noopener">{u}</a>',
                    '<a href="https://uji.co.id/contact-us/" target="_blank" rel="noopener">Contact Us</a>'
                )

            return html2
        except Exception:
            return html

    def inject_cta_links(self, html: str) -> str:
        """Rapikan bagian 'Harga & Konsultasi' agar info kontak tidak dobel dan selalu berupa hyperlink.
    
        Target:
        - Company name (1x) -> link ke Contact Us
        - Email (1x) -> mailto:
        - WhatsApp number (1x) -> wa.me/<number>
        - Contact Us (1x) -> link ke Contact Us
    
        Catatan: fungsi ini sengaja *tidak* menambah CTA jika section tidak ada.
        """
        if not html:
            return html
    
        try:
            import re as _re
    
            company_name = "CV. Java Multi Mandiri"
            contact_url = "https://uji.co.id/contact-us/"
    
            # Ambil email/WA dari company_profile jika tersedia
            email = ""
            wa_number = ""
            if hasattr(self, "company_profile") and isinstance(self.company_profile, dict):
                email = (self.company_profile.get("company_email") or "").strip()
                wa_number = (self.company_profile.get("whatsapp_number") or "").strip()
    
            if not email:
                email = "quotations@jvm.co.id"
            if not wa_number:
                wa_number = "+62 896-2784-2222"
    
            clean_wa = _re.sub(r"[^0-9+]", "", wa_number)
    
            # --- Cari section "Harga & Konsultasi" (HTML hasil markdown_to_html) ---
            heading_re = _re.compile(r"<h2>\s*Harga\s*&(?:amp;)?\s*Konsultasi\s*</h2>", _re.IGNORECASE)
            m = heading_re.search(html)
            if not m:
                return html
    
            section_start = m.end()
            next_heading = _re.search(r"<h[1-3]>.*?</h[1-3]>", html[section_start:], flags=_re.IGNORECASE | _re.DOTALL)
            section_end = section_start + next_heading.start() if next_heading else len(html)
    
            before = html[:section_start]
            section = html[section_start:section_end]
            after = html[section_end:]
    
            # --- 1) Hapus kemunculan kontak yang dobel di section (plain maupun yang sudah jadi <a>) ---
            # Company (anchor + plain)
            section = _re.sub(
                rf'<a[^>]*>\s*{_re.escape(company_name)}\s*</a>',
                "",
                section,
                flags=_re.IGNORECASE,
            )
            section = _re.sub(_re.escape(company_name), "", section, flags=_re.IGNORECASE)
    
            # Email (mailto anchor + plain)
            section = _re.sub(
                rf'<a[^>]*href=["\']mailto:{_re.escape(email)}["\'][^>]*>\s*{_re.escape(email)}\s*</a>',
                "",
                section,
                flags=_re.IGNORECASE,
            )
            section = _re.sub(_re.escape(email), "", section, flags=_re.IGNORECASE)
    
            # WhatsApp (wa.me anchor + plain)
            section = _re.sub(
                r'<a[^>]*href=["\']https://wa\.me/[^"\']+["\'][^>]*>.*?</a>',
                "",
                section,
                flags=_re.IGNORECASE | _re.DOTALL,
            )
            section = _re.sub(r"\+?62[\s\-]?\d[\d\s\-]{7,}", "", section)
    
            # Contact Us (anchor + plain)
            section = _re.sub(
                r'<a[^>]*href=["\']https://uji\.co\.id/contact-us/?["\'][^>]*>\s*Contact Us\s*</a>',
                "",
                section,
                flags=_re.IGNORECASE,
            )
            section = _re.sub(r"\bContact Us\b", "", section, flags=_re.IGNORECASE)
    
            # Rapikan spasi berlebih akibat penghapusan
            section = _re.sub(r"\s{2,}", " ", section)
            section = _re.sub(r"\s+([.,])", r"\1", section)
    
            # --- 2) Sisipkan 1 CTA standar (hyperlink semua) ---
            cta_inline = (
                f' Hubungi <a href="{contact_url}" target="_blank" rel="noopener">{company_name}</a>'
                f' via WhatsApp '
                f'<a href="https://wa.me/{clean_wa}" target="_blank" rel="noopener">{wa_number}</a>'
                f' atau email <a href="mailto:{email}">{email}</a>.'
                f' Anda juga dapat mengirim permintaan penawaran melalui halaman '
                f'<a href="{contact_url}" target="_blank" rel="noopener">Contact Us</a>.'
            )
    
            last_p_close = section.rfind("</p>")
            if last_p_close != -1:
                section = section[:last_p_close] + cta_inline + section[last_p_close:]
            else:
                section = section + cta_inline
    
            return before + section + after
    
        except Exception:
            return html
    def generate_focus_keyphrase(self, title: str, brand: str = "", category: str = "") -> str:
        """Generate an SEO-friendly focus keyphrase that still clearly matches the product.
        Heuristics:
        - Prefer: Brand + core product terms + model/series (if present)
        - Remove marketing fluff and stopwords
        - Keep it concise (2-6 words, ~<=60 chars)
        - Preserve model casing (e.g., RTX-4060, M2, i7-12700H)
        """
        try:
            title = (title or "").strip()
            if not title:
                return ""

            brand_clean = (brand or "").strip()
            brand_tokens_l = set([t.lower() for t in re.findall(r"[A-Za-z0-9]+", brand_clean)]) if brand_clean else set()

            # Tokenize while preserving original token text for casing
            tokens = re.findall(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*", title)
            if not tokens:
                return title

            stopwords = set([
                # Indonesian
                "dan","atau","untuk","dengan","yang","pada","di","ke","dari","ini","itu","sebuah","baru",
                "original","ori","asli","resmi","garansi","termurah","murah","promo","diskon","best","terbaik",
                "ready","stok","stock","gratis","free","bonus","official","store","tokopedia","shopee","lazada",
                "jakarta","indonesia",
                # English
                "and","or","for","with","the","a","an","of","in","on","by","to","from","new",
            ])

            def is_model_like(tok: str) -> bool:
                # Has digits or mixed alnum and length >= 3 often indicates model/series
                t = tok.replace("/", "-")
                has_digit = any(ch.isdigit() for ch in t)
                has_alpha = any(ch.isalpha() for ch in t)
                mixed = has_digit and has_alpha
                return has_digit or (mixed and len(t) >= 3) or (tok.isupper() and len(tok) >= 2)

            # Filter tokens
            core = []
            model = []
            for tok in tokens:
                tl = tok.lower()
                if tl in stopwords:
                    continue
                if tl in brand_tokens_l:
                    continue
                if is_model_like(tok):
                    model.append(tok)
                else:
                    core.append(tok)

            # If core got emptied (e.g., title mostly model), keep some non-stopword tokens
            if not core:
                core = [t for t in tokens if t.lower() not in stopwords]

            # Use category as a hint (last segment) if it adds clarity and is short
            cat_hint = ""
            if category:
                # take last meaningful word from category string
                cat_tokens = re.findall(r"[A-Za-z0-9]+", str(category))
                if cat_tokens:
                    cand = cat_tokens[-1]
                    if cand.lower() not in stopwords and cand.lower() not in brand_tokens_l:
                        cat_hint = cand

            # Build candidate phrase
            phrase_tokens = []
            if brand_clean:
                phrase_tokens.append(brand_clean)

            # take up to 3 core words (keeps phrase natural)
            phrase_tokens.extend(core[:3])

            # optionally add category hint if still short and not already present
            if cat_hint and cat_hint.lower() not in " ".join([p.lower() for p in phrase_tokens]):
                phrase_tokens.append(cat_hint)

            # add up to 2 model tokens (keep concise)
            phrase_tokens.extend(model[:2])

            # Final cleanup: dedupe while preserving order
            seen = set()
            final_tokens = []
            for t in phrase_tokens:
                key = t.lower()
                if key in seen:
                    continue
                seen.add(key)
                final_tokens.append(t)

            # Enforce 2-6 words
            final_tokens = [t for t in final_tokens if t.strip()]
            if len(final_tokens) < 2:
                return title
            if len(final_tokens) > 6:
                final_tokens = final_tokens[:6]

            focus = " ".join(final_tokens).strip()

            # Keep under ~60 chars if possible by trimming from the end
            while len(focus) > 60 and len(final_tokens) > 2:
                final_tokens = final_tokens[:-1]
                focus = " ".join(final_tokens).strip()

            return focus if focus else title
        except Exception:
            return (title or "").strip()
    def build_spec_html(self, specification: str, technical_specs: List[str]) -> str:
        """Build HTML table for product specifications.

        Dirancang untuk menangani:
        - JSON murni (double quote)
        - String dict Python seperti: {'Technical': '{\"Battery\": ".."}', 'Configuration': ' Empty', ...}
        - Fallback ke daftar technical_specs atau teks mentah
        - Mengabaikan struktur yang seluruh isinya hanya 'Empty'
        - Merapikan urutan key, format angka/range, dan satuan (mm, kHz, dll)
        """
        import json, ast, re

        rows: List[Tuple[str, str]] = []

        spec_text = specification or ""
        spec_text = str(spec_text).strip()

        # Jika benar-benar kosong atau hanya kata 'Empty', anggap tidak ada spesifikasi
        if not spec_text or spec_text.lower() == "empty":
            return ""

        parsed_main = None
        parsed_tech = None

        # Helper untuk cek apakah seluruh isi dict hanya 'Empty' / kosong
        def dict_all_empty(d) -> bool:
            for v in d.values():
                if isinstance(v, dict):
                    if not dict_all_empty(v):
                        return False
                else:
                    val = str(v).strip()
                    if val and val.lower() != "empty":
                        return False
            return True

        # Normalisasi teks nilai spesifikasi:
        # - spasi setelah koma
        # - range angka "0.65-600" -> "0.65–600"
        # - spasi sebelum satuan: "600mm" -> "600 mm"
        # - kompres spasi berlebih
        def normalize_value_text(val: str) -> str:
            if val is None:
                return ""
            text = str(val).replace("\u00a0", " ").strip()

            if not text:
                return text

            # koma diikuti spasi
            text = re.sub(r",\s*", ", ", text)

            # angka range: 0.65-600 -> 0.65–600 (en dash)
            text = re.sub(r"(\d(?:[.,]\d+)?)\s*-\s*(\d(?:[.,]\d+)?)", r"\1–\2", text)

            # satuan umum: mm, kHz, MHz, Hz, V, A, W
            units = ["mm", "kHz", "MHz", "Hz", "V", "A", "W"]
            unit_pattern = r"(\d(?:[.,]\d+)?)\s*(" + "|".join(units) + r")\b"
            text = re.sub(unit_pattern, r"\1 \2", text, flags=re.IGNORECASE)

            # hapus spasi sebelum koma
            text = re.sub(r"\s+,", ",", text)

            # kompres spasi berlebih
            text = re.sub(r"\s{2,}", " ", text)

            return text.strip()

        only_empty_structure = False

        # Coba parse jika terlihat seperti struktur dict
        if spec_text.startswith("{"):
            # 1) Coba JSON murni
            try:
                parsed_main = json.loads(spec_text)
                if isinstance(parsed_main, dict) and dict_all_empty(parsed_main):
                    only_empty_structure = True
            except Exception:
                # 2) Coba dict Python, misal {'Technical': '...'}
                try:
                    tmp = ast.literal_eval(spec_text)
                    if isinstance(tmp, dict):
                        parsed_main = tmp

                        # Jika ada key "Technical" berisi JSON string, parse lagi
                        tech_val = tmp.get("Technical") or tmp.get("technical")
                        if isinstance(tech_val, str) and tech_val.strip().startswith("{"):
                            try:
                                parsed_tech = json.loads(tech_val)
                            except Exception:
                                parsed_tech = None

                        # Cek apakah seluruh value cuma 'Empty'
                        if dict_all_empty(parsed_main):
                            only_empty_structure = True
                    else:
                        parsed_main = None
                except Exception:
                    parsed_main = None

        def flatten_dict(d, prefix: str = ""):
            """Ratain nested dict & list jadi (key, value) yang rapi."""
            if not isinstance(d, dict):
                return

            # urutkan key alfabetis agar tampilan konsisten
            for k in sorted(d.keys(), key=lambda x: str(x).lower()):
                v = d[k]
                key = f"{prefix}{k}".strip()

                # Nested dict -> recursive
                if isinstance(v, dict):
                    yield from flatten_dict(v, key + " - ")
                    continue

                # List -> flatten elemen
                if isinstance(v, list):
                    for idx, item in enumerate(v, start=1):
                        if isinstance(item, dict):
                            # contoh: "Mode 1 - ..." / "Mode 2 - ..."
                            yield from flatten_dict(item, f"{key} {idx} - ")
                        else:
                            val = normalize_value_text(str(item).strip())
                            if not val or val.lower() == "empty":
                                continue
                            yield key, val
                    continue

                # Nilai primitif
                val = normalize_value_text(v)
                if not val:
                    continue
                if val.lower() == "empty":
                    continue
                yield key, val

        # Jika ada parsed_tech, utamakan tampilkan isinya sebagai spesifikasi teknis
        if parsed_tech:
            for key, value in flatten_dict(parsed_tech):
                rows.append((key, value))

        # Tambah field lain di parsed_main (misal Configuration, Related) sebagai baris terpisah
        if parsed_main:
            for k in sorted(parsed_main.keys(), key=lambda x: str(x).lower()):
                if k in ("Technical", "technical"):
                    continue
                v = parsed_main[k]
                # jika nested dict / list, ratakan juga
                if isinstance(v, dict):
                    for kk, vv in flatten_dict(v, f"{k} - "):
                        rows.append((kk, vv))
                    continue
                if isinstance(v, list):
                    for idx, item in enumerate(v, start=1):
                        if isinstance(item, dict):
                            for kk, vv in flatten_dict(item, f"{k} {idx} - "):
                                rows.append((kk, vv))
                        else:
                            val = normalize_value_text(str(item).strip())
                            if not val or val.lower() == "empty":
                                continue
                            rows.append((k, val))
                    continue

                val = normalize_value_text(v)
                if not val or val.lower() == "empty":
                    continue
                rows.append((k, val))

        # Jika masih kosong, gunakan technical_specs list dari analysis_data
        if not rows and technical_specs:
            for item in technical_specs:
                if not item:
                    continue
                text_item = str(item).strip()
                if not text_item:
                    continue
                if ":" in text_item:
                    k, v = text_item.split(":", 1)
                    k = k.strip()
                    v = normalize_value_text(v)
                    if not v:
                        continue
                    rows.append((k, v))
                else:
                    v = normalize_value_text(text_item)
                    if not v:
                        continue
                    rows.append(("Spesifikasi", v))

        # Fallback terakhir: pakai teks mentah, tapi hanya jika bukan struktur yang seluruhnya 'Empty'
        if not rows and spec_text and not only_empty_structure:
            rows.append(("Spesifikasi", normalize_value_text(spec_text)))

        # Kalau setelah semua langkah rows tetap kosong, tidak perlu bikin tabel sama sekali
        if not rows:
            return ""

        # Bangun HTML table
        html = ["<table>", "<tbody>"]
        for k, v in rows:
            k_clean = self.sanitize_html_text(k)
            v_clean = self.sanitize_html_text(v)
            html.append(f"<tr><th>{k_clean}</th><td>{v_clean}</td></tr>")
        html.append("</tbody>")
        html.append("</table>")
        return "".join(html)

    def build_faq_html(self, faq_items: List[Dict[str, str]]) -> str:
        """Build HTML content for FAQ list."""
        if not faq_items:
            return ""

        html = ["<div class=\"faq-list\">"]

        for item in faq_items[:5]:
            if isinstance(item, dict):
                q = item.get("q") or item.get("question") or ""
                a = item.get("a") or item.get("answer") or ""
            else:
                try:
                    q, a = item
                except Exception:
                    q, a = "", str(item)

            if not q and not a:
                continue

            html.append("<div class=\"faq-item\">")
            if q:
                html.append(f"<h4>{self.sanitize_html_text(q)}</h4>")
            if a:
                html.append(f"<p>{self.sanitize_html_text(a)}</p>")
            html.append("</div>")
        html.append("</div>")
        return "".join(html)
    def update_output_row(self, output_df: pd.DataFrame, index: int, 
                         product_data: Dict, analysis_data: Dict, 
                         content_data: Dict, keywords: Dict):
        """Update output dataframe row with WooCommerce-style content."""
        try:
            name = (product_data.get('title', '') or '').replace('~', ' ').strip()
            title = name  # exact title reference for Name & SEO keyphrase
            brand = product_data.get('brand', '') or ''
            long_desc = content_data.get('long_description', '') or ''
            short_desc = content_data.get('short_description', '') or ''
            meta_desc = content_data.get('meta_description', '') or ''

            # Bersihkan & format konten agar siap sebagai HTML WordPress
            # Long description -> HTML paragraf + link WhatsApp rapi
            long_desc_clean = self.format_description_for_wordpress(long_desc)
            # Short description & meta description cukup disanitasi saja (tanpa <p>)
            short_desc_clean = self.clean_rich_text(short_desc)
            meta_desc_clean = self.clean_rich_text(meta_desc)
            faq_items = content_data.get('faq', []) or []
            tech_specs = analysis_data.get('technical_specifications', []) or []
            category_specific = analysis_data.get('category_specific', '') or ''
            target_industries = analysis_data.get('target_industries', []) or []

            # Build product categories mengikuti input Excel (kolom Category)
            raw_category = product_data.get('category', '') or ''
            categories: List[str] = []
            if isinstance(raw_category, str):
                # Jika user memakai pemisah seperti "A > B, C | D", kita pecah menjadi beberapa kategori
                for part in re.split(r"[>/,|]", raw_category):
                    part = part.strip()
                    if part:
                        categories.append(part)
            elif raw_category:
                categories.append(str(raw_category))

            product_categories = ", ".join(categories)

            # Build product tags (5-6 SEO tags)
            all_keywords: List[str] = []
            for lst in keywords.values():
                if lst:
                    all_keywords.extend(lst)

            tags: List[str] = []
            seen = set()
            for kw in all_keywords:
                kw_norm = (kw or "").strip()
                if not kw_norm:
                    continue
                key = kw_norm.lower()
                if key in seen:
                    continue
                seen.add(key)
                tags.append(kw_norm)
                if len(tags) >= 6:
                    break
            product_tags = ", ".join(tags)

            # Focus keyphrase
            # Generate an SEO-friendly focus keyphrase that still clearly matches the product.
            # (Brand + core product terms + model/series, concise, minimal fluff)
            focus_keyphrase = self.generate_focus_keyphrase(title=title, brand=brand, category=raw_category)

            # Fallbacks (in case title is empty for a row)
            if not focus_keyphrase:
                focus_keyphrase = (title or "").strip() or name
                if keywords.get("long_tail"):
                    focus_keyphrase = keywords["long_tail"][0]
                elif keywords.get("short_tail"):
                    focus_keyphrase = keywords["short_tail"][0]
                else:
                    focus_keyphrase = analysis_data.get("title_enhanced", focus_keyphrase)
# Specification HTML
            spec_html = self.build_spec_html(product_data.get("specification", ""), tech_specs)

            # FAQ HTML
            faq_html = self.build_faq_html(faq_items)

            # Publication date with incremented time per product
            pub_time = self.publication_base_time + timedelta(hours=index)
            publication_date = pub_time.strftime("%d/%m/%Y %H:%M")

            # Assign to dataframe
            output_df.at[index, "Name"] = title  # exact title
            output_df.at[index, "Brand"] = brand
            output_df.at[index, "Product Description"] = long_desc_clean
            output_df.at[index, "Product Short Description"] = short_desc_clean
            output_df.at[index, "custom_tab_1_title"] = "SPESIFIKASI"
            output_df.at[index, "custom_tab_1_content"] = spec_html
            output_df.at[index, "custom_tab_1_priority"] = "20"
            output_df.at[index, "custom_tab_2_title"] = "FAQ"
            output_df.at[index, "custom_tab_2_content"] = faq_html
            output_df.at[index, "custom_tab_2_priority"] = "23"
            output_df.at[index, "product categories"] = product_categories
            output_df.at[index, "product tags"] = product_tags
            output_df.at[index, "focus keyphrase"] = focus_keyphrase
            output_df.at[index, "meta description"] = meta_desc_clean
            output_df.at[index, "publication_date"] = publication_date

            # Processing metadata
            output_df.at[index, "Processed"] = "Yes"
            output_df.at[index, "Processing Time"] = datetime.now().isoformat()
            output_df.at[index, "Content Quality"] = "AI Generated" if analysis_data else "Fallback"
            output_df.at[index, "image_url"] = product_data.get("image_url", "")

        except Exception as e:
            self.logger.error(f"Error updating row {index}: {str(e)}")



    def prepare_output_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare output dataframe with only the required columns."""
        # Start from empty dataframe but keep index length
        output_df = pd.DataFrame(index=df.index)

        new_columns = [
            "Name",
            "Brand",
            "Product Description",
            "Product Short Description",
            "custom_tab_1_title",
            "custom_tab_1_content",
            "custom_tab_1_priority",
            "custom_tab_2_title",
            "custom_tab_2_content",
            "custom_tab_2_priority",
            "product categories",
            "product tags",
            "focus keyphrase",
            "meta description",
            "publication_date",
            "Processed",
            "Processing Time",
            "Content Quality",
            "image_url",
        ]

        for col in new_columns:
            output_df[col] = ""

        return output_df


    
    def save_progress(self, processed_rows: int, total_rows: int, df: pd.DataFrame):
        """Save processing progress"""
        progress_data = {
            'session_id': self.session_id,
            'processed_rows': processed_rows,
            'total_rows': total_rows,
            'timestamp': datetime.now().isoformat(),
            'input_file': self.input_file,
            'output_file': self.output_file,
            'company_profile': self.company_profile,
            'ai_provider': self.ai_provider,
            'language': self.language,
            'data_mapping': self.data_mapping,
            'processing_mode': self.processing_mode,
            'stats': self.stats,
            'processing_settings': self.processing_settings
        }
        
        try:
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Failed to save progress: {e}")
    
    def load_progress(self) -> Optional[Dict]:
        """Load previous progress if available"""
        temp_dir = self.config['preferences'].get('temp_directory', 'temp')
        
        # Find progress files
        progress_files = []
        if os.path.exists(temp_dir):
            for file in os.listdir(temp_dir):
                if file.startswith('progress_') and file.endswith('.json'):
                    filepath = os.path.join(temp_dir, file)
                    progress_files.append(filepath)
        
        if not progress_files:
            return None
        
        # Show available progress files
        print("\n🔄 FOUND PROGRESS FILES:")
        valid_files = []
        
        for i, filepath in enumerate(progress_files, 1):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                input_file = data.get('input_file', 'Unknown')
                processed = data.get('processed_rows', 0)
                total = data.get('total_rows', 0)
                timestamp = data.get('timestamp', 'Unknown')
                
                print(f"{i}. {os.path.basename(filepath)}")
                print(f"   Input: {input_file}")
                print(f"   Progress: {processed}/{total} ({processed/total*100:.1f}%)")
                print(f"   Last update: {timestamp}")
                
                valid_files.append((filepath, data))
                
            except Exception as e:
                print(f"{i}. {os.path.basename(filepath)} - Error: {e}")
        
        if not valid_files:
            return None
        
        # Select file
        choice = input(f"\nSelect progress file (1-{len(valid_files)}) or 0 to start fresh: ").strip()
        
        if choice == '0':
            return None
        
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(valid_files):
                return valid_files[idx][1]
        except ValueError:
            pass
        
        return None
    
    def process_products(self):
        """Main processing function"""
        start_time = time.time()
        
        # Check for previous progress
        progress = self.load_progress()
        start_row = 0
        
        if progress:
            resume = input("\n📥 Resume previous session? (y/n): ").lower()
            if resume == 'y':
                # Restore session
                start_row = progress['processed_rows']
                self.input_file = progress['input_file']
                self.output_file = progress['output_file']
                self.company_profile = progress['company_profile']
                self.ai_provider = progress['ai_provider']
                self.language = progress['language']
                self.data_mapping = progress['data_mapping']
                self.processing_mode = progress.get('processing_mode', 'sequential')
                self.stats = progress.get('stats', self.stats)
                self.processing_settings = progress.get('processing_settings', self.processing_settings)
                
                # Reinitialize generators
                self.seo_generator = SEOKeywordGenerator(self.language)
                self.ai_generator = AIContentGenerator(
                    self.config,
                    self.company_profile,
                    self.language,
                    self.logger
                )
                
                self.logger.info(f"Resuming from row {start_row}")
        
        # Load and validate data
        try:
            if hasattr(self, 'data_mapping') and self.data_mapping:
                df = pd.read_excel(self.input_file)
                self.logger.info(f"Data loaded: {len(df)} rows")
            else:
                df = self.validate_config()
            
            total_rows = len(df)
            
            # Prepare output
            if start_row > 0 and os.path.exists(self.output_file):
                output_df = pd.read_excel(self.output_file)
                self.logger.info("Existing output file loaded")
            else:
                output_df = self.prepare_output_dataframe(df)
                self.logger.info("New output dataframe created")
            
            # Process based on mode
            self.logger.info(f"\n{'='*70}")
            self.logger.info(f"🚀 PROCESSING STARTED - SEO CONTENT GENERATION")
            self.logger.info(f"{'='*70}")
            self.logger.info(f"📊 Total products: {total_rows}")
            self.logger.info(f"📝 Starting from row: {start_row + 1}")
            self.logger.info(f"⚡ Mode: {self.processing_mode.upper()}")
            self.logger.info(f"🌐 Language: {'Indonesian' if self.language == 'id' else 'English'}")
            
            if self.processing_mode == 'concurrent':
                self.process_concurrent(df, output_df, start_row)
            elif self.processing_mode == 'hybrid':
                self.process_hybrid(df, output_df, start_row)
            else:
                self.process_sequential(df, output_df, start_row)
            
            # Save final output
            output_df.to_excel(self.output_file, index=False)
            
            # Clean up progress file
            if os.path.exists(self.progress_file):
                os.remove(self.progress_file)
            
            # Final statistics
            self.stats['processing_time'] = time.time() - start_time
            self.print_summary()
            
        except KeyboardInterrupt:
            self.logger.warning("\n⚠️ Processing interrupted by user")
            print("\nProgress saved. Run again to resume.")
        except Exception as e:
            self.logger.error(f"\n❌ Processing failed: {str(e)}")
            raise
    
    def process_sequential(self, df: pd.DataFrame, output_df: pd.DataFrame, start_row: int):
        """Sequential processing mode"""
        total_rows = len(df)
        
        for idx in range(start_row, total_rows):
            try:
                row = df.iloc[idx]
                
                # Process product
                product_data, analysis_data, content_data, keywords = self.process_single_product(row, idx)
                
                # Update output
                self.update_output_row(output_df, idx, product_data, analysis_data, content_data, keywords)
                
                # Update stats
                self.stats['total_processed'] += 1
                self.stats['successful'] += 1
                
                # Save progress periodically
                if (idx + 1) % 5 == 0:
                    output_df.to_excel(self.output_file, index=False)
                    self.save_progress(idx + 1, total_rows, df)
                    self.logger.info(f"💾 Progress saved: {idx + 1}/{total_rows}")
                
                # Rate limiting
                delay = self.processing_settings.get('request_delay', 0.5)
                time.sleep(delay)
                
            except Exception as e:
                self.logger.error(f"Failed to process row {idx + 1}: {str(e)}")
                self.stats['failed'] += 1
                continue
    
    def process_concurrent(self, df: pd.DataFrame, output_df: pd.DataFrame, start_row: int):
        """Concurrent processing mode"""
        total_rows = len(df)
        batch_size = self.processing_settings.get('batch_size', 50)
        
        for batch_start in range(start_row, total_rows, batch_size):
            batch_end = min(batch_start + batch_size, total_rows)
            batch_rows = [(idx, df.iloc[idx]) for idx in range(batch_start, batch_end)]
            
            self.logger.info(f"\n📦 Processing batch {batch_start + 1}-{batch_end}/{total_rows}")
            
            # Process batch
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                results = loop.run_until_complete(
                    self.process_batch_async(batch_rows)
                )
            finally:
                loop.close()
            
            # Update output
            for result in results:
                if result and result.get('success'):
                    idx = result['index']
                    self.update_output_row(
                        output_df, 
                        idx,
                        result['product_data'],
                        result['analysis_data'],
                        result['content_data'],
                        result['keywords']
                    )
                    self.stats['successful'] += 1
                else:
                    self.stats['failed'] += 1
                
                self.stats['total_processed'] += 1
            
            # Save progress
            output_df.to_excel(self.output_file, index=False)
            self.save_progress(batch_end, total_rows, df)
            
            # Brief pause between batches
            time.sleep(1)
    
    async def process_batch_async(self, batch_rows: List[Tuple[int, pd.Series]]) -> List[Dict]:
        """Process batch of products asynchronously"""
        semaphore = asyncio.Semaphore(self.processing_settings.get('semaphore_limit', 20))
        connector = aiohttp.TCPConnector(
            limit=self.processing_settings.get('concurrent_limit', 50),
            limit_per_host=self.processing_settings.get('semaphore_limit', 20)
        )
        
        timeout = aiohttp.ClientTimeout(total=self.ai_config.get('timeout', 300))
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = []
            
            for idx, row in batch_rows:
                # Add delay between task starts
                if tasks:
                    await asyncio.sleep(self.processing_settings.get('request_delay', 0.1))
                
                task = asyncio.create_task(
                    self.process_single_product_async(session, semaphore, row, idx)
                )
                tasks.append(task)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle exceptions
            processed_results = []
            for result in results:
                if isinstance(result, Exception):
                    self.logger.error(f"Batch processing error: {result}")
                    processed_results.append(None)
                else:
                    processed_results.append(result)
            
            return processed_results
    
    def process_hybrid(self, df: pd.DataFrame, output_df: pd.DataFrame, start_row: int):
        """Hybrid processing mode - mix of sequential and concurrent"""
        total_rows = len(df)
        batch_size = self.processing_settings.get('batch_size', 10)
        
        idx = start_row
        while idx < total_rows:
            # Check if we can do a concurrent batch
            if idx + batch_size <= total_rows:
                # Concurrent batch
                batch_end = idx + batch_size
                self.logger.info(f"\n⚡ Concurrent batch {idx + 1}-{batch_end}")
                
                batch_rows = [(i, df.iloc[i]) for i in range(idx, batch_end)]
                
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                try:
                    results = loop.run_until_complete(
                        self.process_batch_async(batch_rows)
                    )
                finally:
                    loop.close()
                
                # Update output
                for result in results:
                    if result and result.get('success'):
                        result_idx = result['index']
                        self.update_output_row(
                            output_df,
                            result_idx,
                            result['product_data'],
                            result['analysis_data'],
                            result['content_data'],
                            result['keywords']
                        )
                        self.stats['successful'] += 1
                    else:
                        self.stats['failed'] += 1
                    
                    self.stats['total_processed'] += 1
                
                idx = batch_end
                
            else:
                # Sequential processing for remaining items
                try:
                    row = df.iloc[idx]
                    product_data, analysis_data, content_data, keywords = self.process_single_product(row, idx)
                    self.update_output_row(output_df, idx, product_data, analysis_data, content_data, keywords)
                    
                    self.stats['total_processed'] += 1
                    self.stats['successful'] += 1
                    
                except Exception as e:
                    self.logger.error(f"Failed to process row {idx + 1}: {str(e)}")
                    self.stats['failed'] += 1
                
                idx += 1
            
            # Save progress periodically
            if idx % 20 == 0 or idx >= total_rows:
                output_df.to_excel(self.output_file, index=False)
                self.save_progress(idx, total_rows, df)
    
    def print_summary(self):
        """Print processing summary"""
        duration = self.stats['processing_time']
        total = self.stats['total_processed']
        successful = self.stats['successful']
        failed = self.stats['failed']
        
        if total > 0:
            success_rate = (successful / total) * 100
            products_per_minute = (total / duration) * 60 if duration > 0 else 0
            avg_quality = self.stats['content_quality_score'] / total if total > 0 else 0
        else:
            success_rate = 0
            products_per_minute = 0
            avg_quality = 0
        
        print("\n" + "="*70)
        print("📊 PROCESSING SUMMARY - SEO CONTENT GENERATION")
        print("="*70)
        print(f"✅ Session ID: {self.session_id}")
        print(f"✅ Total Processed: {total}")
        print(f"✅ Successful: {successful} ({success_rate:.1f}%)")
        print(f"❌ Failed: {failed}")
        print(f"🔄 Fallbacks Used: {self.stats['fallback_used']}")
        print(f"📡 API Calls: {self.stats['api_calls']}")
        print(f"🔑 Keywords Generated: {self.stats['keywords_generated']}")
        print(f"📈 Avg Content Quality: {avg_quality:.1f}/100")
        print(f"⏱️  Duration: {duration:.1f} seconds")
        print(f"⚡ Performance: {products_per_minute:.1f} products/minute")
        print(f"📁 Output: {self.output_file}")
        print("="*70)

def main():
    """Main entry point"""
    try:
        print("\n🚀 ADVANCED SEO CONTENT GENERATOR")
        print("Version: 2.0 - Enhanced Edition")
        print("Features: SEO Keywords, Long Descriptions, WhatsApp CTA")
        print("="*70)
        
        generator = AdvancedContentGenerator()
        generator.get_user_config()
        generator.process_products()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        print("Progress has been saved. Run again to resume.")
    except Exception as e:
        print(f"\n❌ Critical error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()