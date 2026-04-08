# hybrid_langchain_fixed.py
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Fixed LangChain imports for newer versions
try:
    # For newer langchain versions (>=0.1.0)
    from langchain_core.documents import Document
    from langchain.text_splitter import CharacterTextSplitter
except ImportError:
    try:
        # For older langchain versions
        from langchain.schema import Document
        from langchain.text_splitter import CharacterTextSplitter
    except ImportError:
        # If LangChain is not installed, create a simple Document class
        class Document:
            def __init__(self, page_content, metadata=None):
                self.page_content = page_content
                self.metadata = metadata or {}
        
        CharacterTextSplitter = None
        print("Using built-in Document class (LangChain not fully installed)")

class LangChainHybridSearch:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./langchain_chromadb")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.langchain_docs = []
        self.setup_data()
    
    def setup_data(self):
        # Clear existing
        try:
            self.client.delete_collection("products")
        except:
            pass
        
        self.collection = self.client.create_collection("products")
        
        # Product data with more items
        products = [
            {
                "name": "Sony WH-1000XM5 Headphones",
                "desc": "Wireless noise cancelling headphones with exceptional sound quality for music lovers",
                "keywords": "headphones audio wireless music earphones",
                "cat": "Audio",
                "price": 399,
                "brand": "Sony"
            },
            {
                "name": "Nike Air Max Running Shoes",
                "desc": "Comfortable athletic footwear with air cushion technology for runners",
                "keywords": "shoes footwear running sports athletic",
                "cat": "Footwear",
                "price": 150,
                "brand": "Nike"
            },
            {
                "name": "MacBook Pro Laptop",
                "desc": "Apple laptop computer for developers with high performance processor",
                "keywords": "laptop computer apple programming development",
                "cat": "Electronics",
                "price": 1999,
                "brand": "Apple"
            },
            {
                "name": "Bose QuietComfort Headphones",
                "desc": "Premium wireless headphones with noise cancellation for immersive audio experience",
                "keywords": "headphones audio wireless earphones bose",
                "cat": "Audio",
                "price": 349,
                "brand": "Bose"
            },
            {
                "name": "Adidas Ultraboost Shoes",
                "desc": "Responsive running footwear with energy return for athletic performance",
                "keywords": "shoes running sports footwear adidas",
                "cat": "Footwear",
                "price": 180,
                "brand": "Adidas"
            },
            {
                "name": "Dell XPS Laptop",
                "desc": "Powerful computer for business and programming with large screen",
                "keywords": "laptop computer dell windows development",
                "cat": "Electronics",
                "price": 1899,
                "brand": "Dell"
            },
            {
                "name": "iPhone 15 Pro",
                "desc": "Apple smartphone with advanced camera system and fast processor",
                "keywords": "smartphone apple mobile phone ios",
                "cat": "Electronics",
                "price": 1099,
                "brand": "Apple"
            },
            {
                "name": "JBL Flip 6 Speaker",
                "desc": "Portable Bluetooth speaker with powerful sound and waterproof design",
                "keywords": "speaker audio bluetooth portable wireless",
                "cat": "Audio",
                "price": 129,
                "brand": "JBL"
            },
            {
                "name": "Samsung Galaxy S24",
                "desc": "Android smartphone with AI features and high-resolution camera",
                "keywords": "smartphone samsung android mobile",
                "cat": "Electronics",
                "price": 999,
                "brand": "Samsung"
            },
            {
                "name": "Logitech MX Master 3S Mouse",
                "desc": "Wireless ergonomic mouse for productivity and programming",
                "keywords": "mouse computer wireless peripheral",
                "cat": "Electronics",
                "price": 99,
                "brand": "Logitech"
            }
        ]
        
        for i, p in enumerate(products):
            # Create enhanced text for better search
            enhanced_text = f"{p['name']}. {p['desc']}. Keywords: {p['keywords']}. Brand: {p['brand']}"
            emb = self.model.encode(enhanced_text).tolist()
            
            self.collection.add(
                ids=[f"p{i}"],
                embeddings=[emb],
                documents=[p['desc']],
                metadatas=[{
                    "name": p['name'],
                    "category": p['cat'],
                    "price": p['price'],
                    "keywords": p['keywords'],
                    "brand": p['brand']
                }]
            )
            
            # Create LangChain document
            doc = Document(
                page_content=f"{p['name']}: {p['desc']}",
                metadata={
                    "name": p['name'],
                    "category": p['cat'],
                    "price": p['price'],
                    "brand": p['brand'],
                    "id": f"p{i}"
                }
            )
            self.langchain_docs.append(doc)
        
        self.products = products
        return len(products)
    
    def keyword_search(self, query, category=None):
        """Strict keyword matching"""
        query_words = set(query.lower().split())
        
        results = []
        for product in self.products:
            # Check if query words appear in name, desc, or keywords
            text_to_search = f"{product['name']} {product['desc']} {product['keywords']} {product['brand']}".lower()
            
            # Count matching words
            matches = sum(1 for word in query_words if word in text_to_search)
            
            if matches > 0:
                score = matches / len(query_words)
                
                # Apply category filter
                if category and product['cat'] != category:
                    continue
                    
                results.append({
                    'metadata': {
                        'name': product['name'],
                        'category': product['cat'],
                        'price': product['price'],
                        'brand': product['brand']
                    },
                    'document': product['desc'],
                    'score': score,
                    'matched_words': matches,
                    'search_type': 'keyword'
                })
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return results
    
    def vector_search(self, query, category=None, threshold=0.2):
        """Vector similarity search with threshold"""
        query_emb = self.model.encode(query).tolist()
        
        # Build filter
        where_filter = {}
        if category:
            where_filter["category"] = category
        
        try:
            results = self.collection.query(
                query_embeddings=[query_emb],
                n_results=15,
                where=where_filter if where_filter else None,
                include=["documents", "metadatas", "distances"]
            )
            
            formatted_results = []
            if results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    distance = results['distances'][0][i]
                    similarity = 1.0 - min(distance, 1.0)
                    
                    if similarity > threshold:
                        metadata = results['metadatas'][0][i]
                        formatted_results.append({
                            'metadata': {
                                'name': metadata['name'],
                                'category': metadata['category'],
                                'price': metadata['price'],
                                'brand': metadata['brand']
                            },
                            'document': results['documents'][0][i],
                            'score': similarity,
                            'search_type': 'vector'
                        })
            
            formatted_results.sort(key=lambda x: x['score'], reverse=True)
            return formatted_results
            
        except Exception as e:
            st.error(f"Vector search error: {e}")
            return []
    
    def hybrid_search(self, query, category=None, keyword_weight=0.7):
        """Hybrid search combining keyword and vector methods"""
        # Get results from both methods
        keyword_results = self.keyword_search(query, category)
        vector_results = self.vector_search(query, category, threshold=0.15)
        
        # Combine scores
        combined = {}
        
        # Add keyword results (higher weight)
        for result in keyword_results:
            product_name = result['metadata']['name']
            # Boost score based on matched words
            boost = 1 + (0.1 * result.get('matched_words', 0))
            score = result['score'] * keyword_weight * boost
            
            combined[product_name] = {
                **result,
                'score': score,
                'search_type': 'keyword_boosted'
            }
        
        # Add vector results (lower weight)
        for result in vector_results:
            product_name = result['metadata']['name']
            score = result['score'] * (1 - keyword_weight)
            
            if product_name in combined:
                combined[product_name]['score'] += score
                combined[product_name]['search_type'] = 'hybrid'
            else:
                combined[product_name] = {
                    **result,
                    'score': score,
                    'search_type': 'vector_only'
                }
        
        # Sort and return
        results = sorted(combined.values(), key=lambda x: x['score'], reverse=True)
        
        # Apply category boost
        if category:
            for result in results:
                if result['metadata']['category'] == category:
                    result['score'] *= 1.15
        
        return results
    
    def get_langchain_documents(self, query, category=None, k=3, keyword_weight=0.7):
        """Get documents in LangChain format for integration - FIXED version"""
        # Call hybrid_search correctly without 'k' parameter
        results = self.hybrid_search(query, category, keyword_weight)
        
        # Take top k results
        langchain_docs = []
        for result in results[:k]:
            doc = Document(
                page_content=f"{result['metadata']['name']}: {result['document']}",
                metadata={
                    **result['metadata'],
                    "relevance_score": float(result['score']),
                    "search_type": result.get('search_type', 'unknown')
                }
            )
            langchain_docs.append(doc)
        
        return langchain_docs

def main():
    st.set_page_config(
        page_title="Hybrid Search with LangChain",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Hybrid Search Engine with LangChain Support")
    st.markdown("### Keyword + Vector Search | LangChain Compatible")
    
    # Initialize search engine
    if 'searcher' not in st.session_state:
        with st.spinner("Initializing search engine..."):
            st.session_state.searcher = LangChainHybridSearch()
            st.success(f"✅ Ready! Loaded {len(st.session_state.searcher.products)} products")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        search_type = st.selectbox(
            "Search Method",
            ["Hybrid (Recommended)", "Keyword Only", "Vector Only"],
            index=0
        )
        
        if search_type == "Hybrid (Recommended)":
            keyword_weight = st.slider(
                "Keyword Importance",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
                help="70% keyword, 30% vector - best for product search"
            )
        
        st.header("📂 Filters")
        
        categories = ["All"] + list(set(p['cat'] for p in st.session_state.searcher.products))
        category = st.selectbox("Category", categories)
        
        # Price range
        prices = [p['price'] for p in st.session_state.searcher.products]
        min_price, max_price = st.slider(
            "Price Range ($)",
            min_value=min(prices),
            max_value=max(prices),
            value=(min(prices), max(prices)),
            step=50
        )
        
        # Number of results
        num_results = st.slider("Number of Results", 1, 10, 5)
        
        st.header("📊 Database Info")
        if st.button("Show Statistics"):
            st.info(f"📦 Total Products: {len(st.session_state.searcher.products)}")
            st.write("**Categories:**")
            for cat in set(p['cat'] for p in st.session_state.searcher.products):
                count = sum(1 for p in st.session_state.searcher.products if p['cat'] == cat)
                st.write(f"- {cat}: {count} products")
    
    # Main search area
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "🔎 Search products:",
            placeholder="e.g., 'wireless headphones', 'running shoes', 'laptop', 'Apple'",
            key="query"
        )
    with col2:
        search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Quick example buttons
    st.markdown("**Quick searches:**")
    cols = st.columns(5)
    examples = ["headphones", "running shoes", "laptop", "Apple", "wireless"]
    for col, example in zip(cols, examples):
        if col.button(f"🔸 {example}", use_container_width=True):
            query = example
            search_clicked = True
    
    # Perform search
    if search_clicked and query:
        category_filter = None if category == "All" else category
        
        with st.spinner("Searching..."):
            if "Hybrid" in search_type:
                results = st.session_state.searcher.hybrid_search(
                    query, category_filter, keyword_weight if 'keyword_weight' in locals() else 0.7
                )
            elif "Keyword" in search_type:
                results = st.session_state.searcher.keyword_search(query, category_filter)
            else:
                results = st.session_state.searcher.vector_search(query, category_filter)
        
        # Apply price filter and limit results
        filtered_results = [
            r for r in results 
            if min_price <= r['metadata']['price'] <= max_price
        ][:num_results]
        
        # Display results
        if filtered_results:
            st.success(f"✨ Found {len(filtered_results)} products")
            
            for result in filtered_results:
                metadata = result['metadata']
                score = result['score']
                
                with st.container():
                    cols = st.columns([2, 1, 1, 1])
                    
                    # Product name with icon
                    icon = "🎧" if metadata['category'] == "Audio" else "👟" if metadata['category'] == "Footwear" else "💻"
                    cols[0].markdown(f"**{icon} {metadata['name']}**")
                    cols[0].caption(result['document'][:120])
                    
                    cols[1].markdown(f"📂 {metadata['category']}")
                    cols[1].markdown(f"🏷️ {metadata['brand']}")
                    
                    cols[2].markdown(f"💰 ${metadata['price']}")
                    cols[2].markdown(f"🎯 {score:.1%}")
                    
                    # Search type badge
                    if result.get('search_type') == 'hybrid':
                        cols[3].markdown("🏆 **Best Match**")
                    elif result.get('search_type') == 'keyword_boosted':
                        cols[3].markdown("📝 **Keyword**")
                    else:
                        cols[3].markdown("🧠 **Similar**")
                    
                    st.divider()
            
            # LangChain format demo
            with st.expander("🔗 View as LangChain Documents"):
                st.markdown("**Results in LangChain Document format:**")
                langchain_docs = st.session_state.searcher.get_langchain_documents(
                    query, category_filter, k=3, 
                    keyword_weight=keyword_weight if 'keyword_weight' in locals() else 0.7
                )
                
                for i, doc in enumerate(langchain_docs, 1):
                    st.markdown(f"**Document {i}:**")
                    st.code(f"page_content: {doc.page_content}")
                    st.json(doc.metadata)
                    st.markdown("---")
                
                # Show how to use with LangChain
                st.markdown("**Usage with LangChain:**")
                st.code("""
# These documents can be used directly with LangChain
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# Use the documents in a LangChain chain
# qa_chain = RetrievalQA.from_chain_type(
#     llm=OpenAI(),
#     retriever=your_retriever  # Use our documents as context
# )

# Or use them as context in prompts
context = "\\n".join([doc.page_content for doc in langchain_docs])
prompt = f"Based on these products: {context}\\nAnswer the question: {query}"
                """)
        
        else:
            st.warning("😕 No products match your criteria. Try different filters.")
    
    elif search_clicked and not query:
        st.warning("⚠️ Please enter a search query.")

if __name__ == "__main__":
    main()