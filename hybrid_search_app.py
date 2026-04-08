# improved_hybrid_search.py
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class ImprovedHybridSearch:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./improved_chromadb")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.setup_data()
    
    def setup_data(self):
        # Clear existing
        try:
            self.client.delete_collection("products")
        except:
            pass
        
        self.collection = self.client.create_collection("products")
        
        # Product data with better descriptions
        products = [
            {
                "name": "Sony WH-1000XM5 Headphones",
                "desc": "Wireless noise cancelling headphones with exceptional sound quality for music lovers",
                "keywords": "headphones audio wireless music earphones",
                "cat": "Audio",
                "price": 399
            },
            {
                "name": "Nike Air Max Running Shoes",
                "desc": "Comfortable athletic footwear with air cushion technology for runners",
                "keywords": "shoes footwear running sports athletic",
                "cat": "Footwear",
                "price": 150
            },
            {
                "name": "MacBook Pro Laptop",
                "desc": "Apple laptop computer for developers with high performance processor",
                "keywords": "laptop computer apple programming development",
                "cat": "Electronics",
                "price": 1999
            },
            {
                "name": "Bose QuietComfort Headphones",
                "desc": "Premium wireless headphones with noise cancellation for immersive audio experience",
                "keywords": "headphones audio wireless earphones bose",
                "cat": "Audio",
                "price": 349
            },
            {
                "name": "Adidas Ultraboost Shoes",
                "desc": "Responsive running footwear with energy return for athletic performance",
                "keywords": "shoes running sports footwear adidas",
                "cat": "Footwear",
                "price": 180
            },
            {
                "name": "Dell XPS Laptop",
                "desc": "Powerful computer for business and programming with large screen",
                "keywords": "laptop computer dell windows development",
                "cat": "Electronics",
                "price": 1899
            }
        ]
        
        for i, p in enumerate(products):
            # Create enhanced text for better search
            enhanced_text = f"{p['name']}. {p['desc']}. Keywords: {p['keywords']}"
            emb = self.model.encode(enhanced_text).tolist()
            
            self.collection.add(
                ids=[f"p{i}"],
                embeddings=[emb],
                documents=[p['desc']],
                metadatas=[{
                    "name": p['name'],
                    "category": p['cat'],
                    "price": p['price'],
                    "keywords": p['keywords']
                }]
            )
        
        self.products = products
    
    def keyword_search(self, query, category=None):
        """Strict keyword matching"""
        query_words = set(query.lower().split())
        
        results = []
        for i, product in enumerate(self.products):
            # Check if query words appear in name, desc, or keywords
            text_to_search = f"{product['name']} {product['desc']} {product['keywords']}".lower()
            
            # Count matching words
            matches = sum(1 for word in query_words if word in text_to_search)
            
            if matches > 0:
                score = matches / len(query_words)  # Percentage of words matched
                
                # Apply category filter
                if category and product['cat'] != category:
                    continue
                    
                results.append({
                    'metadata': {
                        'name': product['name'],
                        'category': product['cat'],
                        'price': product['price']
                    },
                    'document': product['desc'],
                    'score': score,
                    'matched_words': matches
                })
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        return results
    
    def vector_search(self, query, category=None, threshold=0.3):
        """Vector search with similarity threshold"""
        query_emb = self.model.encode(query).tolist()
        
        # Get all products
        all_data = self.collection.get()
        if not all_data['embeddings']:
            return []
        
        # Calculate similarities
        similarities = cosine_similarity([query_emb], all_data['embeddings'])[0]
        
        results = []
        for i, sim in enumerate(similarities):
            # Only include if similarity above threshold
            if sim > threshold:
                metadata = all_data['metadatas'][i]
                
                # Apply category filter
                if category and metadata['category'] != category:
                    continue
                
                results.append({
                    'metadata': metadata,
                    'document': all_data['documents'][i],
                    'score': sim,
                    'similarity': sim
                })
        
        # Sort by similarity
        results.sort(key=lambda x: x['score'], reverse=True)
        return results
    
    def hybrid_search(self, query, category=None, keyword_weight=0.7):
        """
        Hybrid search with emphasis on keyword matching
        keyword_weight: higher = more importance on exact word matching
        """
        # Get results
        keyword_results = self.keyword_search(query, category)
        vector_results = self.vector_search(query, category, threshold=0.2)
        
        # Combine scores
        combined = {}
        
        # Add keyword results (higher weight)
        for i, result in enumerate(keyword_results):
            product_name = result['metadata']['name']
            # Boost keyword matches significantly
            score = result['score'] * keyword_weight * (1 + 0.1 * result.get('matched_words', 0))
            combined[product_name] = {
                **result,
                'score': score,
                'source': 'keyword'
            }
        
        # Add vector results (lower weight)
        for i, result in enumerate(vector_results):
            product_name = result['metadata']['name']
            vector_score = result['score'] * (1 - keyword_weight)
            
            if product_name in combined:
                combined[product_name]['score'] += vector_score
                combined[product_name]['source'] = 'hybrid'
            else:
                combined[product_name] = {
                    **result,
                    'score': vector_score,
                    'source': 'vector'
                }
        
        # Sort and return
        results = sorted(combined.values(), key=lambda x: x['score'], reverse=True)
        
        # Boost exact category matches
        if category:
            for result in results:
                if result['metadata']['category'] == category:
                    result['score'] *= 1.2
        
        return results

def main():
    st.title("🔍 Improved Hybrid Search")
    st.markdown("### With Better Filtering to Remove Irrelevant Results")
    
    # Initialize
    searcher = ImprovedHybridSearch()
    
    # Sidebar
    with st.sidebar:
        st.header("Search Settings")
        
        search_type = st.selectbox(
            "Search Method",
            ["Hybrid (Recommended)", "Keyword Only", "Vector Only"]
        )
        
        keyword_weight = st.slider(
            "Keyword Match Importance",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            help="Higher = exact word matching matters more"
        )
        
        category = st.selectbox(
            "Category Filter",
            ["All", "Audio", "Electronics", "Footwear"]
        )
    
    # Search
    query = st.text_input(
        "🔎 Search products:",
        placeholder="e.g., 'headphones', 'running shoes', 'laptop for programming'"
    )
    
    if query and st.button("Search", type="primary"):
        category_filter = None if category == "All" else category
        
        if search_type == "Hybrid (Recommended)":
            results = searcher.hybrid_search(query, category_filter, keyword_weight)
        elif search_type == "Keyword Only":
            results = searcher.keyword_search(query, category_filter)
        else:
            results = searcher.vector_search(query, category_filter)
        
        # Display results
        if results:
            st.success(f"Found {len(results)} relevant results")
            
            for result in results:
                metadata = result['metadata']
                score = result['score']
                
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        st.markdown(f"**🎧 {metadata['name']}**" if "headphones" in query.lower() 
                                   else f"**💻 {metadata['name']}**" if "laptop" in query.lower()
                                   else f"**👟 {metadata['name']}**")
                        st.caption(result['document'])
                    
                    with col2:
                        st.markdown(f"**Category:** {metadata['category']}")
                        st.markdown(f"**Price:** 💰 ${metadata['price']}")
                    
                    with col3:
                        relevance = "🎯 High Relevance" if score > 0.5 else "📌 Medium Relevance" if score > 0.3 else "🔍 Low Relevance"
                        st.markdown(f"**Match Score:** {score:.2%}")
                        st.markdown(f"**{relevance}**")
                    
                    st.divider()
        else:
            st.warning("No results found. Try different keywords!")

if __name__ == "__main__":
    main()