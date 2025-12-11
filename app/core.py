"""
SciLitQA Core Components
- DocumentProcessor: PDF parsing with section-aware chunking
- RAGEngine: Retrieval-Augmented Generation pipeline
"""
import re
from typing import Optional, Tuple, List, Dict, Any
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredPDFLoader


class DocumentProcessor:
    """Parent-Child chunking with section-aware metadata enrichment."""
    
    HEADER_CATEGORIES = {'Title', 'Header', 'Section-header'}
    SKIP_CATEGORIES = {'PageBreak', 'Footer', 'PageNumber'}
    SECTION_PATTERNS = [
        'abstract', 'introduction', 'background', 'method', 'approach', 'experiment',
        'result', 'discussion', 'conclusion', 'reference', 'related work', 'appendix',
        'model', 'architecture', 'training', 'evaluation', 'analysis', 'acknowledgment'
    ]
    
    # Noise detection thresholds
    MIN_TEXT_LENGTH = 5
    MIN_ALPHA_RATIO = 0.4
    MAX_SINGLE_CHAR_RATIO = 0.5
    MIN_AVG_WORD_LENGTH = 2.0
    
    def __init__(self, parent_chunk_size=1536, child_chunk_size=384, 
                 parent_overlap=300, child_overlap=96, min_chunk_length=50):
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.min_chunk_length = min_chunk_length
        
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size, chunk_overlap=parent_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size, chunk_overlap=child_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def _is_noise(self, text: str) -> bool:
        """Detect OCR artifacts using heuristics."""
        text = text.strip()
        if len(text) < self.MIN_TEXT_LENGTH:
            return True
        words = text.split()
        if not words:
            return True
        alpha_ratio = sum(c.isalpha() for c in text) / len(text)
        single_char_ratio = sum(len(w) == 1 for w in words) / len(words)
        avg_word_len = sum(len(w) for w in words) / len(words)
        return (alpha_ratio < self.MIN_ALPHA_RATIO or 
                single_char_ratio > self.MAX_SINGLE_CHAR_RATIO or 
                avg_word_len < self.MIN_AVG_WORD_LENGTH)
    
    def _clean_text(self, text: str) -> str:
        """Remove noise and normalize whitespace."""
        lines = [re.sub(r'\s+', ' ', l.strip()) for l in text.split('\n') 
                 if not self._is_noise(l.strip())]
        return re.sub(r'\n{3,}', '\n\n', '\n'.join(filter(None, lines))).strip()
    
    def _is_section_header(self, text: str) -> bool:
        """Check if text matches a known section pattern."""
        text_lower = text.lower().strip()
        for pattern in self.SECTION_PATTERNS:
            if text_lower == pattern or text_lower.startswith(pattern):
                return True
            words = text_lower.split()
            if len(words) >= 2 and words[0].replace('.', '').isdigit():
                rest = ' '.join(words[1:])
                if rest == pattern or rest.startswith(pattern):
                    return True
        return False
    
    def _extract_metadata(self, elements: List[Document]) -> Dict[str, Any]:
        """Extract title and sections from parsed elements."""
        metadata = {'title': None, 'sections': []}
        for elem in elements:
            cat = elem.metadata.get('category', '')
            cleaned = self._clean_text(elem.page_content)
            if not cleaned or len(cleaned) < 3:
                continue
            if not metadata['title'] and cat == 'Title':
                if '@' not in cleaned and 'university' not in cleaned.lower() and len(cleaned.split()) >= 4:
                    metadata['title'] = cleaned
            if cat in self.HEADER_CATEGORIES and self._is_section_header(cleaned):
                if cleaned not in metadata['sections']:
                    metadata['sections'].append(cleaned)
        return metadata
    
    def _build_section_text(self, elements: List[Document]) -> Tuple[str, List[Dict]]:
        """Build text with section position tracking."""
        parts, section_info, pos = [], [], 0
        for elem in elements:
            cat = elem.metadata.get('category', '')
            if cat in self.SKIP_CATEGORIES:
                continue
            cleaned = self._clean_text(elem.page_content)
            if not cleaned:
                continue
            
            if cat in self.HEADER_CATEGORIES and self._is_section_header(cleaned):
                marker = f"\n\n## {cleaned}\n\n"
                parts.append(marker)
                pos += len(marker)
                section_info.append({'section': cleaned, 'start_pos': pos})
            else:
                content = cleaned + "\n\n"
                parts.append(content)
                pos += len(content)
        return ''.join(parts), section_info
    
    def _get_section(self, pos: int, section_info: List[Dict]) -> str:
        """Get section name for a position."""
        section = "Document"
        for info in section_info:
            if info['start_pos'] <= pos:
                section = info['section']
        return section

    def process_pdf(self, pdf_path: Path) -> List[Document]:
        """Process PDF → chunks with section metadata."""
        pdf_path = Path(pdf_path)
        source = pdf_path.name
        
        loader = UnstructuredPDFLoader(str(pdf_path), mode="elements")
        elements = loader.load()
        
        metadata = self._extract_metadata(elements)
        full_text, section_info = self._build_section_text(elements)
        chunks = self._chunk_with_metadata(full_text, section_info, metadata, source)
        
        return chunks

    def process_text(self, text: str, source: str) -> List[Document]:
        """Process raw text → chunks."""
        cleaned = self._clean_text(text)
        chunks = self._chunk_with_metadata(cleaned, [], {'title': source, 'sections': []}, source)
        return chunks
    
    def _chunk_with_metadata(self, full_text: str, section_info: List[Dict],
                              metadata: Dict, source: str) -> List[Document]:
        """Apply Parent-Child chunking with section tracking."""
        parents = self.parent_splitter.split_documents(
            [Document(page_content=full_text, metadata={"source": source})]
        )
        
        title = metadata.get('title')
        chunks, search_pos = [], 0
        
        for pidx, parent in enumerate(parents):
            for child in self.child_splitter.split_documents([parent]):
                raw = child.page_content
                if len(raw.strip()) < self.min_chunk_length:
                    continue
                
                pos = full_text.find(raw[:80], search_pos)
                if pos == -1:
                    pos = full_text.find(raw[:80])
                if pos != -1:
                    search_pos = pos + 1
                section = self._get_section(pos, section_info)
                
                prefix = []
                if title:
                    prefix.append(f"Title: {title}")
                if section != "Document":
                    prefix.append(f"Section: {section}")
                enriched = f"{' | '.join(prefix)}\n\n{raw}" if prefix else raw
                
                child.page_content = enriched
                child.metadata.update({
                    "parent_text": parent.page_content, "source": source,
                    "section": section, "doc_title": title, "raw_text": raw, "parent_idx": pidx
                })
                chunks.append(child)
        
        return chunks


class RAGEngine:
    """Main RAG Pipeline with Pinecone storage and retrieval."""
    
    def __init__(self, llm_client, embedding_model, reranker_model, pinecone_index, embedding_dim: int = 768):
        self.llm = llm_client
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.index = pinecone_index
        self.embedding_dim = embedding_dim
        self.doc_processor = DocumentProcessor()
        self.doc_id_counter = 0
    
    def _document_exists(self, source_name: str) -> bool:
        """Check if document already exists in Pinecone."""
        try:
            dummy_vector = [0.0] * self.embedding_dim
            response = self.index.query(
                vector=dummy_vector,
                filter={"source": source_name},
                top_k=1,
                include_metadata=False
            )
            return bool(response['matches'])
        except Exception:
            return False
    
    def _upsert_chunks_to_pinecone(self, child_chunks: List[Document]):
        """Embed and upsert chunks to Pinecone."""
        texts_to_embed = [chunk.page_content for chunk in child_chunks]
        vectors = self.embedding_model.embed_documents(texts_to_embed)
        
        vectors_to_upsert = []
        for i, (chunk, vector) in enumerate(zip(child_chunks, vectors)):
            metadata = {
                "page_content": chunk.page_content,
                "raw_text": chunk.metadata.get("raw_text", chunk.page_content),
                "parent_text": chunk.metadata["parent_text"],
                "source": chunk.metadata["source"],
                "section": chunk.metadata.get("section", "Unknown"),
                "doc_title": chunk.metadata.get("doc_title", chunk.metadata["source"]),
            }
            
            vec_id = f"{chunk.metadata['source']}-chunk_{self.doc_id_counter}"
            self.doc_id_counter += 1
            
            vectors_to_upsert.append({
                "id": vec_id,
                "values": vector,
                "metadata": metadata
            })

        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            self.index.upsert(vectors=batch)

    def add_document_from_pdf(self, pdf_path: str):
        """Process and ingest a PDF file."""
        pdf_path = Path(pdf_path)
        source_name = pdf_path.name

        if self._document_exists(source_name):
            return
        child_chunks = self.doc_processor.process_pdf(pdf_path)
        self._upsert_chunks_to_pinecone(child_chunks)

    def add_document_from_text(self, full_text: str, source_name: str):
        """Process and ingest raw text."""
        if self._document_exists(source_name):
            return
        child_chunks = self.doc_processor.process_text(full_text, source_name)
        self._upsert_chunks_to_pinecone(child_chunks)
    
    def _retrieve_and_rerank(self, query: str, top_k: int = 5, 
                              initial_retrieval: int = 30, source_filter: str = None) -> List[str]:
        """Retrieve and rerank relevant contexts."""
        query_vector = self.embedding_model.embed_query(query)
        
        filter_dict = {"source": source_filter} if source_filter else None
        
        response = self.index.query(
            vector=query_vector,
            top_k=initial_retrieval,
            include_metadata=True,
            filter=filter_dict
        )
        retrieved_matches = response['matches']

        if not retrieved_matches:
            return []

        rerank_pairs = [(query, match['metadata']['page_content']) for match in retrieved_matches]
        rerank_scores = self.reranker_model.predict(rerank_pairs)
        
        scored_matches = sorted(zip(rerank_scores, retrieved_matches), key=lambda x: x[0], reverse=True)
        
        top_matches = [match for score, match in scored_matches[:top_k]]
        context_chunks = [match['metadata']['parent_text'] for match in top_matches]
        
        return list(dict.fromkeys(context_chunks))

    def _generate_answer(self, query: str, context_list: List[str]) -> str:
        """Generate answer from context using LLM."""
        if not context_list:
            final_context_str = "No context was found."
        else:
            final_context_str = "\n\n---\n\n".join(context_list)
        
        prompt = f"""You are a helpful research assistant. Extract and synthesize information from the provided context to answer the question accurately.

**Context:**
{final_context_str}

**Question:**
{query}

**Instructions:**
- Extract specific facts, numbers, and details from the context
- Combine relevant information into a comprehensive answer
- Be precise and cite specific information when available

**Answer:**"""
        
        response = self.llm.invoke(prompt)
        return response.content

    def answer_question(self, query: str, source_filter: str = None) -> str:
        """Full RAG pipeline: retrieve → rerank → generate."""
        contexts = self._retrieve_and_rerank(query, top_k=5, source_filter=source_filter)
        return self._generate_answer(query, contexts)

    def answer_with_contexts(self, query: str, top_k: int = 5, 
                              source_filter: str = None) -> Tuple[str, List[str]]:
        """Return both answer and retrieved contexts."""
        contexts = self._retrieve_and_rerank(query, top_k=top_k, source_filter=source_filter)
        answer = self._generate_answer(query, contexts)
        return answer, contexts

