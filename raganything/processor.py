"""
Document processing functionality for RAGAnything

Contains methods for parsing documents and processing multimodal content
"""

# 中文导读：这个模块承载“文件 -> 解析结果 -> 文本入库 -> 多模态入库”的主流程，
# 同时维护解析缓存、doc_status 状态和多模态处理完成标记。

from __future__ import annotations

import os
import time
import hashlib
import json
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

from raganything.base import DocStatus
from raganything.parser import MineruParser, MineruExecutionError, get_parser
from raganything.utils import (
    separate_content,
    insert_text_content,
    insert_text_content_with_multimodal_content,
    get_processor_for_type,
    format_table_body,
    get_equation_text_and_format,
    get_table_body,
    normalize_caption_list,
)
import asyncio
from lightrag.utils import compute_mdhash_id


class ProcessorMixin:
    """ProcessorMixin class containing document processing functionality for RAGAnything"""

    def _get_file_reference(self, file_path: str) -> str:
        """
        Get file reference based on use_full_path configuration.

        Args:
            file_path: Path to the file (can be absolute or relative)

        Returns:
            str: Full path if use_full_path is True, otherwise basename
        """
        if self.config.use_full_path:
            return str(file_path)
        else:
            return os.path.basename(file_path)

    def _generate_cache_key(
        self, file_path: Path, parse_method: str = None, **kwargs
    ) -> str:
        """
        Generate cache key based on file path and parsing configuration

        Args:
            file_path: Path to the file
            parse_method: Parse method used
            **kwargs: Additional parser parameters

        Returns:
            str: Cache key for the file and configuration
        """

        # 缓存 key 同时绑定文件路径、修改时间、解析器和关键解析参数；
        # 文件或参数任一变化都会自然生成新 key。
        mtime = file_path.stat().st_mtime

        # 只把会影响解析结果的配置写入签名，避免无关 kwargs 造成缓存失效。
        config_dict = {
            "file_path": str(file_path.absolute()),
            "mtime": mtime,
            "parser": self.config.parser,
            "parse_method": parse_method or self.config.parse_method,
        }

        # 将相关 kwargs 加入配置签名。
        relevant_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            in [
                "lang",
                "device",
                "start_page",
                "end_page",
                "formula",
                "table",
                "backend",
                "source",
            ]
        }
        config_dict.update(relevant_kwargs)

        # 使用排序后的 JSON 做哈希，保证相同配置在不同运行中得到稳定 key。
        config_str = json.dumps(config_dict, sort_keys=True)
        cache_key = hashlib.md5(config_str.encode()).hexdigest()

        return cache_key

    @staticmethod
    def _current_doc_status_timestamp() -> str:
        """Return a stable UTC timestamp for doc_status bookkeeping."""
        return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())

    async def _ensure_doc_status_record(
        self,
        doc_id: str,
        file_path: str,
        *,
        scheme_name: str | None = None,
        status: DocStatus = DocStatus.READY,
    ) -> Dict[str, Any]:
        """Create a minimal doc_status entry when LightRAG has not created one yet."""
        current_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
        if current_doc_status:
            return current_doc_status

        timestamp = self._current_doc_status_timestamp()
        doc_status_payload: Dict[str, Any] = {
            "status": status,
            "content": "",
            "content_summary": "",
            "content_length": 0,
            "error_msg": "",
            "chunks_count": 0,
            "chunks_list": [],
            "created_at": timestamp,
            "updated_at": timestamp,
            "file_path": self._get_file_reference(file_path),
        }
        if scheme_name is not None:
            doc_status_payload["scheme_name"] = scheme_name

        await self.lightrag.doc_status.upsert({doc_id: doc_status_payload})
        await self.lightrag.doc_status.index_done_callback()
        return await self.lightrag.doc_status.get_by_id(doc_id) or doc_status_payload

    async def _upsert_doc_status(
        self,
        doc_id: str,
        file_path: str,
        *,
        scheme_name: str | None = None,
        **updates,
    ) -> Dict[str, Any]:
        """Merge doc_status updates while preserving any existing LightRAG fields."""
        current_doc_status = await self._ensure_doc_status_record(
            doc_id,
            file_path,
            scheme_name=scheme_name,
        )
        updated_doc_status = {
            **current_doc_status,
            **updates,
            "updated_at": self._current_doc_status_timestamp(),
        }
        await self.lightrag.doc_status.upsert({doc_id: updated_doc_status})
        await self.lightrag.doc_status.index_done_callback()
        return updated_doc_status

    async def _get_multimodal_status_record(self, doc_id: str) -> Dict[str, Any] | None:
        """Get compatibility multimodal completion state when doc_status cannot store it."""
        if (
            not hasattr(self, "multimodal_status_cache")
            or self.multimodal_status_cache is None
        ):
            return None

        return await self.multimodal_status_cache.get_by_id(doc_id)

    async def _set_multimodal_status_record(self, doc_id: str, processed: bool) -> None:
        """Persist multimodal completion state in a separate KV namespace."""
        if (
            not hasattr(self, "multimodal_status_cache")
            or self.multimodal_status_cache is None
        ):
            return

        await self.multimodal_status_cache.upsert(
            {
                doc_id: {
                    "multimodal_processed": processed,
                    "updated_at": self._current_doc_status_timestamp(),
                }
            }
        )
        await self.multimodal_status_cache.index_done_callback()

    async def _get_multimodal_processed_flag(
        self, doc_id: str, doc_status: Dict[str, Any] | None = None
    ) -> bool:
        """Read multimodal completion state from doc_status or compatibility cache."""
        if doc_status is not None and "multimodal_processed" in doc_status:
            return bool(doc_status.get("multimodal_processed", False))

        compatibility_status = await self._get_multimodal_status_record(doc_id)
        if compatibility_status is not None:
            return bool(compatibility_status.get("multimodal_processed", False))

        return False

    def _generate_content_based_doc_id(self, content_list: List[Dict[str, Any]]) -> str:
        """
        Generate doc_id based on document content

        Args:
            content_list: Parsed content list

        Returns:
            str: Content-based document ID with doc- prefix
        """
        from lightrag.utils import compute_mdhash_id

        # 用解析后的核心内容生成 doc_id，使相同内容在不同路径下也能保持稳定。
        content_hash_data = []

        for item in content_list:
            if isinstance(item, dict):
                # 文本内容使用正文文本。
                if item.get("type") == "text" and item.get("text"):
                    content_hash_data.append(item["text"].strip())
                # 其他内容类型使用关键标识字段。
                elif item.get("type") == "image" and item.get("img_path"):
                    content_hash_data.append(f"image:{item['img_path']}")
                elif item.get("type") == "table" and item.get("table_body"):
                    content_hash_data.append(f"table:{item['table_body']}")
                elif item.get("type") == "equation" and item.get("text"):
                    content_hash_data.append(f"equation:{item['text']}")
                else:
                    # 其他类型回退为字符串表示。
                    content_hash_data.append(str(item))

        # 将不同块串成内容签名，再交给 LightRAG 的 hash 工具生成标准 doc- 前缀 ID。
        content_signature = "\n".join(content_hash_data)

        # 根据内容生成 doc_id。
        doc_id = compute_mdhash_id(content_signature, prefix="doc-")

        return doc_id

    async def _get_cached_result(
        self, cache_key: str, file_path: Path, parse_method: str = None, **kwargs
    ) -> tuple[List[Dict[str, Any]], str] | None:
        """
        Get cached parsing result if available and valid

        Args:
            cache_key: Cache key to look up
            file_path: Path to the file for mtime check
            parse_method: Parse method used
            **kwargs: Additional parser parameters

        Returns:
            tuple[List[Dict[str, Any]], str] | None: (content_list, doc_id) or None if not found/invalid
        """
        if not hasattr(self, "parse_cache") or self.parse_cache is None:
            return None

        try:
            cached_data = await self.parse_cache.get_by_id(cache_key)
            if not cached_data:
                return None

            # 先比对文件修改时间；磁盘文件变化后，旧解析结果不再可信。
            current_mtime = file_path.stat().st_mtime
            cached_mtime = cached_data.get("mtime", 0)

            if current_mtime != cached_mtime:
                self.logger.debug(f"Cache invalid - file modified: {cache_key}")
                return None

            # 再比对解析配置；同一文件用不同 OCR/页码/后端也应重新解析。
            cached_config = cached_data.get("parse_config", {})
            current_config = {
                "parser": self.config.parser,
                "parse_method": parse_method or self.config.parse_method,
            }

            # 将相关 kwargs 加入当前配置。
            relevant_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in [
                    "lang",
                    "device",
                    "start_page",
                    "end_page",
                    "formula",
                    "table",
                    "backend",
                    "source",
                ]
            }
            current_config.update(relevant_kwargs)

            if cached_config != current_config:
                self.logger.debug(f"Cache invalid - config changed: {cache_key}")
                return None

            content_list = cached_data.get("content_list", [])
            doc_id = cached_data.get("doc_id")

            if content_list and doc_id:
                self.logger.debug(
                    f"Found valid cached parsing result for key: {cache_key}"
                )
                return content_list, doc_id
            else:
                self.logger.debug(
                    f"Cache incomplete - missing content or doc_id: {cache_key}"
                )
                return None

        except Exception as e:
            self.logger.warning(f"Error accessing parse cache: {e}")

        return None

    async def _store_cached_result(
        self,
        cache_key: str,
        content_list: List[Dict[str, Any]],
        doc_id: str,
        file_path: Path,
        parse_method: str = None,
        **kwargs,
    ) -> None:
        """
        Store parsing result in cache

        Args:
            cache_key: Cache key to store under
            content_list: Content list to cache
            doc_id: Content-based document ID
            file_path: Path to the file for mtime storage
            parse_method: Parse method used
            **kwargs: Additional parser parameters
        """
        if not hasattr(self, "parse_cache") or self.parse_cache is None:
            return

        try:
            # 缓存中记录 mtime 和解析配置，读取时用它们判断是否还能复用。
            file_mtime = file_path.stat().st_mtime

            # 只保存会影响解析结果的参数，避免缓存元数据过度膨胀。
            parse_config = {
                "parser": self.config.parser,
                "parse_method": parse_method or self.config.parse_method,
            }

            # 将相关 kwargs 加入配置。
            relevant_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in [
                    "lang",
                    "device",
                    "start_page",
                    "end_page",
                    "formula",
                    "table",
                    "backend",
                    "source",
                ]
            }
            parse_config.update(relevant_kwargs)

            cache_data = {
                cache_key: {
                    "content_list": content_list,
                    "doc_id": doc_id,
                    "mtime": file_mtime,
                    "parse_config": parse_config,
                    "cached_at": time.time(),
                    "cache_version": "1.0",
                }
            }
            await self.parse_cache.upsert(cache_data)
            # 确保数据持久化到磁盘。
            await self.parse_cache.index_done_callback()
            self.logger.info(f"Stored parsing result in cache: {cache_key}")
        except Exception as e:
            self.logger.warning(f"Error storing to parse cache: {e}")

    async def parse_document(
        self,
        file_path: str,
        output_dir: str = None,
        parse_method: str = None,
        display_stats: bool = None,
        **kwargs,
    ) -> tuple[List[Dict[str, Any]], str]:
        """
        Parse document with caching support

        Args:
            file_path: Path to the file to parse
            output_dir: Output directory (defaults to config.parser_output_dir)
            parse_method: Parse method (defaults to config.parse_method)
            display_stats: Whether to display content statistics (defaults to config.display_content_stats)
            **kwargs: Additional parameters for parser (e.g., lang, device, start_page, end_page, formula, table, backend, source)

        Returns:
            tuple[List[Dict[str, Any]], str]: (content_list, doc_id)
        """
        # 参数未显式传入时统一回落到配置对象，保证 API 与配置文件行为一致。
        if output_dir is None:
            output_dir = self.config.parser_output_dir
        if parse_method is None:
            parse_method = self.config.parse_method
        if display_stats is None:
            display_stats = self.config.display_content_stats

        self.logger.info(f"Starting document parsing: {file_path}")

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        callback_file = str(file_path)
        callback_manager = getattr(self, "callback_manager", None)
        parse_start_time = time.time()
        if callback_manager is not None:
            callback_manager.dispatch(
                "on_parse_start",
                file_path=callback_file,
                parser=self.config.parser,
            )

        # 解析前先查缓存；命中时可以跳过外部解析器，尤其对 PDF/OCR 很省时间。
        cache_key = self._generate_cache_key(file_path, parse_method, **kwargs)

        # 缓存命中也会触发回调，方便上层监控统计真实耗时和块数量。
        cached_result = await self._get_cached_result(
            cache_key, file_path, parse_method, **kwargs
        )
        if cached_result is not None:
            content_list, doc_id = cached_result
            self.logger.info(f"Using cached parsing result for: {file_path}")
            if display_stats:
                self.logger.info(
                    f"* Total blocks in cached content_list: {len(content_list)}"
                )
            if callback_manager is not None:
                duration = time.time() - parse_start_time
                callback_manager.dispatch(
                    "on_parse_complete",
                    file_path=callback_file,
                    content_blocks=len(content_list),
                    doc_id=doc_id,
                    duration_seconds=duration,
                )
            return content_list, doc_id

        # 根据扩展名选择解析入口；各解析器内部再处理具体后端差异。
        ext = file_path.suffix.lower()

        try:
            doc_parser = getattr(self, "doc_parser", None)
            if doc_parser is None:
                doc_parser = get_parser(self.config.parser)
                self.doc_parser = doc_parser

            # 记录解析器和解析方法信息。
            self.logger.info(
                f"Using {self.config.parser} parser with method: {parse_method}"
            )

            if ext in [".pdf"]:
                self.logger.info("Detected PDF file, using parser for PDF...")
                content_list = await asyncio.to_thread(
                    doc_parser.parse_pdf,
                    pdf_path=file_path,
                    output_dir=output_dir,
                    method=parse_method,
                    **kwargs,
                )
            elif ext in [
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tiff",
                ".tif",
                ".gif",
                ".webp",
            ]:
                self.logger.info("Detected image file, using parser for images...")
                try:
                    content_list = await asyncio.to_thread(
                        doc_parser.parse_image,
                        image_path=file_path,
                        output_dir=output_dir,
                        **kwargs,
                    )
                except NotImplementedError:
                    # 当前解析器不支持图片时回退到 MinerU，尽量保持图片输入可用。
                    self.logger.warning(
                        f"{self.config.parser} parser doesn't support image parsing, falling back to MinerU"
                    )
                    content_list = await asyncio.to_thread(
                        MineruParser().parse_image,
                        image_path=file_path,
                        output_dir=output_dir,
                        **kwargs,
                    )
            elif ext in [
                ".doc",
                ".docx",
                ".ppt",
                ".pptx",
                ".xls",
                ".xlsx",
                ".html",
                ".htm",
                ".xhtml",
            ]:
                self.logger.info(
                    "Detected Office or HTML document, using parser for Office/HTML..."
                )
                content_list = await asyncio.to_thread(
                    doc_parser.parse_office_doc,
                    doc_path=file_path,
                    output_dir=output_dir,
                    **kwargs,
                )
            else:
                # 其他或未知格式使用通用解析入口。
                self.logger.info(
                    f"Using generic parser for {ext} file (method={parse_method})..."
                )
                content_list = await asyncio.to_thread(
                    doc_parser.parse_document,
                    file_path=file_path,
                    method=parse_method,
                    output_dir=output_dir,
                    **kwargs,
                )

        except MineruExecutionError as e:
            self.logger.error(f"Mineru command failed: {e}")
            if callback_manager is not None:
                callback_manager.dispatch(
                    "on_parse_error",
                    file_path=callback_file,
                    error=e,
                    parser=self.config.parser,
                )
            raise
        except Exception as e:
            self.logger.error(
                f"Error during parsing with {self.config.parser} parser: {str(e)}"
            )
            if callback_manager is not None:
                callback_manager.dispatch(
                    "on_parse_error",
                    file_path=callback_file,
                    error=e,
                    parser=self.config.parser,
                )
            raise

        msg = f"Parsing {file_path} complete! Extracted {len(content_list)} content blocks"
        self.logger.info(msg)

        if len(content_list) == 0:
            raise ValueError("Parsing failed: No content was extracted")

        # 用解析内容生成稳定 doc_id，而不是依赖文件名。
        doc_id = self._generate_content_based_doc_id(content_list)

        # 解析成功后写入缓存，下一次相同文件和参数可直接复用 content_list/doc_id。
        await self._store_cached_result(
            cache_key, content_list, doc_id, file_path, parse_method, **kwargs
        )

        # 按需显示内容统计。
        if display_stats:
            self.logger.info("\nContent Information:")
            self.logger.info(f"* Total blocks in content_list: {len(content_list)}")

            # 按类型统计内容块数量。
            block_types: Dict[str, int] = {}
            for block in content_list:
                if isinstance(block, dict):
                    block_type = block.get("type", "unknown")
                    if isinstance(block_type, str):
                        block_types[block_type] = block_types.get(block_type, 0) + 1

            self.logger.info("* Content block types:")
            for block_type, count in block_types.items():
                self.logger.info(f"  - {block_type}: {count}")

        if callback_manager is not None:
            duration = time.time() - parse_start_time
            callback_manager.dispatch(
                "on_parse_complete",
                file_path=callback_file,
                content_blocks=len(content_list),
                doc_id=doc_id,
                duration_seconds=duration,
            )

        return content_list, doc_id

    async def _process_multimodal_content(
        self,
        multimodal_items: List[Dict[str, Any]],
        file_path: str,
        doc_id: str,
        pipeline_status: Optional[Any] = None,
        pipeline_status_lock: Optional[Any] = None,
    ):
        """
        Process multimodal content (using specialized processors)

        Args:
            multimodal_items: List of multimodal items
            file_path: File path (for reference)
            doc_id: Document ID for proper chunk association
            pipeline_status: Pipeline status object
            pipeline_status_lock: Pipeline status lock
        """

        if not multimodal_items:
            self.logger.debug("No multimodal content to process")
            return

        callback_manager = getattr(self, "callback_manager", None)
        mm_start_time = time.time()
        if callback_manager is not None:
            callback_manager.dispatch(
                "on_multimodal_start",
                file_path=file_path,
                item_count=len(multimodal_items),
                doc_id=doc_id,
            )

        # 多模态处理需要访问 LightRAG 的 chunk/vector/graph 存储，先确保它们可用。
        init_result = await self._ensure_lightrag_initialized()
        if not init_result or not init_result.get("success"):
            self.logger.error(
                "LightRAG initialization failed; skipping multimodal processing"
            )
            return

        # 注意：LightRAG 可能在“正文处理完成”后先把文档标为 PROCESSED；
        # 这里额外检查 multimodal_processed，避免漏处理或重复处理多模态块。
        try:
            existing_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
            if existing_doc_status:
                # 检查多模态内容是否已经处理完成。
                multimodal_processed = await self._get_multimodal_processed_flag(
                    doc_id, existing_doc_status
                )

                if multimodal_processed:
                    self.logger.info(
                        f"Document {doc_id} multimodal content is already processed"
                    )
                    return

                # 即使状态已是 DocStatus.PROCESSED（正文处理完成），
                # 只要多模态尚未完成，仍需继续处理多模态内容。
                doc_status = existing_doc_status.get("status", "")
                if doc_status == DocStatus.PROCESSED and not multimodal_processed:
                    self.logger.info(
                        f"Document {doc_id} text processing is complete, but multimodal content still needs processing"
                    )
                    # 继续执行多模态处理。
                elif doc_status == DocStatus.PROCESSED and multimodal_processed:
                    self.logger.info(
                        f"Document {doc_id} is fully processed (text + multimodal)"
                    )
                    return

        except Exception as e:
            self.logger.debug(f"Error checking document status for {doc_id}: {e}")
            # 状态检查失败时继续处理，避免缓存问题阻塞主流程。

        # 优先走类型感知批处理，统一生成多模态描述、chunk、实体和关系。
        log_message = "Starting multimodal content processing..."
        self.logger.info(log_message)
        if pipeline_status_lock and pipeline_status:
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

        try:
            await self._process_multimodal_content_batch_type_aware(
                multimodal_items=multimodal_items, file_path=file_path, doc_id=doc_id
            )

            # 批处理成功后标记多模态阶段完成，最终文档状态才算完整。
            await self._mark_multimodal_processing_complete(doc_id)

            log_message = "Multimodal content processing complete"
            self.logger.info(log_message)
            if pipeline_status_lock and pipeline_status:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)

            if callback_manager is not None:
                duration = time.time() - mm_start_time
                callback_manager.dispatch(
                    "on_multimodal_complete",
                    file_path=file_path,
                    processed_count=len(multimodal_items),
                    duration_seconds=duration,
                    doc_id=doc_id,
                )

        except Exception as e:
            self.logger.error(f"Error in multimodal processing: {e}")
            # 批处理失败时降级为逐条处理，提高容错性，避免整个文档直接失败。
            self.logger.warning("Falling back to individual multimodal processing")
            await self._process_multimodal_content_individual(
                multimodal_items, file_path, doc_id
            )

            # 即使走了回退路径，也标记多模态内容已处理。
            await self._mark_multimodal_processing_complete(doc_id)

    async def _process_multimodal_content_individual(
        self, multimodal_items: List[Dict[str, Any]], file_path: str, doc_id: str
    ):
        """
        Process multimodal content individually (fallback method)

        Args:
            multimodal_items: List of multimodal items
            file_path: File path (for reference)
            doc_id: Document ID for proper chunk association
        """
        # 逐条回退路径仍遵循 use_full_path 配置，保证引用来源格式一致。
        file_name = self._get_file_reference(file_path)

        # 先收集所有多模态 chunk 结果，再统一写入图谱，减少中途失败造成的半成品。
        all_chunk_results = []
        multimodal_chunk_ids = []
        has_chart_results = False

        # 多模态 chunk 接在正文 chunk 之后，保持同一文档内的顺序可追踪。
        existing_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
        existing_chunks_count = (
            existing_doc_status.get("chunks_count", 0) if existing_doc_status else 0
        )

        for i, item in enumerate(multimodal_items):
            try:
                content_type = item.get("type", "unknown")
                self.logger.info(
                    f"Processing item {i + 1}/{len(multimodal_items)}: {content_type} content"
                )

                # 根据内容类型选择专用处理器；没有专用处理器时使用 generic 兜底。
                processor = get_processor_for_type(self.modal_processors, content_type, item)

                if processor:
                    # 参数 item_info 提供页码和原始索引，用于从 content_list 提取邻近上下文。
                    item_info = {
                        "page_idx": item.get("page_idx", 0),
                        "index": item.get("_content_list_index", i),
                        "doc_id": doc_id or file_path,
                        "type": content_type,
                    }

                    # 处理器返回增强描述与实体信息，稍后统一合并进图谱。
                    (
                        enhanced_caption,
                        entity_info,
                        chunk_results,
                    ) = await processor.process_multimodal_content(
                        modal_content=item,
                        content_type=content_type,
                        file_path=file_name,
                        item_info=item_info,  # Pass item info for context extraction
                        batch_mode=True,
                        doc_id=doc_id,  # Pass doc_id for proper association
                        chunk_order_index=existing_chunks_count
                        + i,  # Proper order index
                    )

                    # 收集 chunk 结果，稍后批量处理。
                    all_chunk_results.extend(chunk_results)
                    has_chart_results |= entity_info.get("entity_type") == "chart"

                    # 从 entity_info 中提取处理器实际创建的 chunk_id。
                    if entity_info and "chunk_id" in entity_info:
                        chunk_id = entity_info["chunk_id"]
                        multimodal_chunk_ids.append(chunk_id)

                    self.logger.info(
                        f"{content_type} processing complete: {entity_info.get('entity_name', 'Unknown')}"
                    )
                else:
                    self.logger.warning(
                        f"No suitable processor found for {content_type} type content"
                    )

            except Exception as e:
                self.logger.error(f"Error processing multimodal content: {str(e)}")
                self.logger.debug("Exception details:", exc_info=True)
                continue

        # 更新 doc_status，将多模态 chunk 纳入标准 chunks_list。
        if multimodal_chunk_ids:
            try:
                # 获取当前文档状态。
                current_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)

                if current_doc_status:
                    existing_chunks_list = current_doc_status.get("chunks_list", [])
                    existing_chunks_count = current_doc_status.get("chunks_count", 0)

                    # 将多模态 chunk 加入标准 chunks_list。
                    updated_chunks_list = existing_chunks_list + multimodal_chunk_ids
                    updated_chunks_count = existing_chunks_count + len(
                        multimodal_chunk_ids
                    )

                    # 用整合后的 chunk 列表更新文档状态。
                    await self.lightrag.doc_status.upsert(
                        {
                            doc_id: {
                                **current_doc_status,  # Keep existing fields
                                "chunks_list": updated_chunks_list,  # Integrated chunks list
                                "chunks_count": updated_chunks_count,  # Updated total count
                                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                            }
                        }
                    )

                    # 确保 doc_status 更新持久化到磁盘。
                    await self.lightrag.doc_status.index_done_callback()

                    self.logger.info(
                        f"Updated doc_status with {len(multimodal_chunk_ids)} multimodal chunks integrated into chunks_list"
                    )

            except Exception as e:
                self.logger.warning(
                    f"Error updating doc_status with multimodal chunks: {e}"
                )

        # 批量合并所有多模态处理结果，流程类似正文处理。
        if all_chunk_results:
            await self._batch_merge_lightrag_style_type_aware(
                all_chunk_results, file_path, doc_id, preserve_document_index=has_chart_results
            )

        self.logger.info("Individual multimodal content processing complete")

        # 标记多模态内容已处理。
        await self._mark_multimodal_processing_complete(doc_id)

    async def _process_multimodal_content_batch_type_aware(
        self, multimodal_items: List[Dict[str, Any]], file_path: str, doc_id: str
    ):
        """
        Type-aware batch processing that selects correct processors based on content type.
        This is the corrected implementation that handles different modality types properly.

        Args:
            multimodal_items: List of multimodal items with different types
            file_path: File path for citation
            doc_id: Document ID for proper association
        """
        if not multimodal_items:
            self.logger.debug("No multimodal content to process")
            return

        # 读取正文已有 chunk 数量，多模态 chunk 从其后继续编号。
        try:
            existing_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
            existing_chunks_count = (
                existing_doc_status.get("chunks_count", 0) if existing_doc_status else 0
            )
        except Exception:
            existing_chunks_count = 0

        # 复用 LightRAG 的并发上限，避免多模态 LLM 调用压垮后端。
        semaphore = asyncio.Semaphore(getattr(self.lightrag, "max_parallel_insert", 2))

        # 进度跟踪变量。
        total_items = len(multimodal_items)
        completed_count = 0
        progress_lock = asyncio.Lock()

        # 记录处理开始。
        self.logger.info(f"Starting to process {total_items} multimodal content items")

        # 阶段 1：并发调用对应模态的处理器生成描述和主实体信息。
        async def process_single_item_with_correct_processor(
            item: Dict[str, Any], index: int, file_path: str
        ):
            """Process single item using the correct processor for its type"""
            nonlocal completed_count
            async with semaphore:
                try:
                    content_type = item.get("type", "unknown")

                    # 按内容类型选择图片/表格/公式/generic 处理器。
                    processor = get_processor_for_type(
                        self.modal_processors, content_type, item
                    )

                    if not processor:
                        self.logger.warning(
                            f"No processor found for type: {content_type}"
                        )
                        return None

                    item_info = {
                        "page_idx": item.get("page_idx", 0),
                        "index": item.get("_content_list_index", index),
                        "doc_id": doc_id or file_path,
                        "type": content_type,
                    }

                    # 这里只生成描述，不立即写存储，便于后面按 LightRAG 批量格式落库。
                    (
                        description,
                        entity_info,
                    ) = await processor.generate_description_only(
                        modal_content=item,
                        content_type=content_type,
                        item_info=item_info,
                        entity_name=None,  # Let LLM auto-generate
                    )

                    # 进度更新放在轻量锁里，避免多个并发任务同时写计数。
                    async with progress_lock:
                        completed_count += 1
                        if (
                            completed_count % max(1, total_items // 10) == 0
                            or completed_count == total_items
                        ):
                            progress_percent = (completed_count / total_items) * 100
                            self.logger.info(
                                f"Multimodal chunk generation progress: {completed_count}/{total_items} ({progress_percent:.1f}%)"
                            )

                    return {
                        "index": index,
                        "content_type": content_type,
                        "description": description,
                        "entity_info": entity_info,
                        "original_item": item,
                        "item_info": item_info,
                        "chunk_order_index": existing_chunks_count + index,
                        "processor": processor,  # Keep reference to the processor used
                        "file_path": file_path,  # Add file_path to the result
                    }

                except Exception as e:
                    # 即使出错也更新进度，且不阻塞其他任务。
                    async with progress_lock:
                        completed_count += 1
                        if (
                            completed_count % max(1, total_items // 10) == 0
                            or completed_count == total_items
                        ):
                            progress_percent = (completed_count / total_items) * 100
                            self.logger.info(
                                f"Multimodal chunk generation progress: {completed_count}/{total_items} ({progress_percent:.1f}%)"
                            )

                    self.logger.error(
                        f"Error generating description for {content_type} item {index}: {e}"
                    )
                    return None

        # 所有多模态块并发生成描述；单个失败会在 gather 后被过滤。
        tasks = [
            asyncio.create_task(
                process_single_item_with_correct_processor(item, i, file_path)
            )
            for i, item in enumerate(multimodal_items)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 只保留成功生成描述的数据，失败项已记录日志，不阻塞整篇文档。
        multimodal_data_list = []
        for result in results:
            if isinstance(result, Exception):
                self.logger.error(f"Task failed: {result}")
                continue
            if result is not None:
                multimodal_data_list.append(result)

        if not multimodal_data_list:
            self.logger.warning("No valid multimodal descriptions generated")
            return

        self.logger.info(
            f"Generated descriptions for {len(multimodal_data_list)}/{len(multimodal_items)} multimodal items using correct processors"
        )

        # 阶段 2：转换成 LightRAG 标准 chunk 结构，后续索引/图谱接口可直接复用。
        lightrag_chunks = self._convert_to_lightrag_chunks_type_aware(
            multimodal_data_list, file_path, doc_id
        )

        # 阶段 3：写入文本 chunk 存储和 chunk 向量库。
        await self._store_chunks_to_lightrag_storage_type_aware(lightrag_chunks)

        # 阶段 3.5：先写入每个多模态块的主实体，保证检索能命中模态描述本身。
        await self._store_multimodal_main_entities(
            multimodal_data_list, lightrag_chunks, file_path, doc_id
        )

        # 跟踪 chunk_id，用于更新 doc_status。
        chunk_ids = list(lightrag_chunks.keys())

        # 阶段 4：调用 LightRAG 的批量实体/关系抽取，补充正文式知识图谱边。
        chart_items = [
            data for data in multimodal_data_list if "_chart_record" in data["entity_info"]
        ]
        chart_chunk_ids = {data["chunk_id"] for data in chart_items}
        generic_chunks = {key: chunk for key, chunk in lightrag_chunks.items()
                          if key not in chart_chunk_ids}
        chunk_results = await self._batch_extract_entities_lightrag_style_type_aware(
            generic_chunks
        ) if generic_chunks else []

        # 阶段 5：补充多模态块特有的 belongs_to 关系，连接 chunk 与主实体。
        enhanced_chunk_results = await self._batch_add_belongs_to_relations_type_aware(
            chunk_results, multimodal_data_list
        )
        if chart_items:
            from raganything_chart.native import chart_chunk_results

            for data in chart_items:
                chunk_id = data["chunk_id"]
                enhanced_chunk_results.append(await chart_chunk_results(
                    self.lightrag, data["entity_info"], chunk_id, lightrag_chunks[chunk_id]
                ))

        # 阶段 6：把抽取结果合并进 LightRAG 图谱存储。
        await self._batch_merge_lightrag_style_type_aware(
            enhanced_chunk_results, file_path, doc_id, preserve_document_index=bool(chart_items)
        )

        # 阶段 7：更新 doc_status 的 chunks_list，让文档状态包含新增多模态 chunk。
        await self._update_doc_status_with_chunks_type_aware(doc_id, chunk_ids)

    def _convert_to_lightrag_chunks_type_aware(
        self, multimodal_data_list: List[Dict[str, Any]], file_path: str, doc_id: str
    ) -> Dict[str, Any]:
        """Convert multimodal data to LightRAG standard chunks format"""

        chunks = {}

        for data in multimodal_data_list:
            description = data["description"]
            entity_info = data["entity_info"]
            chunk_order_index = data["chunk_order_index"]
            content_type = data["content_type"]
            original_item = data["original_item"]

            # 根据内容类型应用对应的 chunk 模板。
            formatted_chunk_content = self._apply_chunk_template(
                content_type, original_item, description
            )

            # 生成 chunk_id。
            chunk_id = compute_mdhash_id(formatted_chunk_content, prefix="chunk-")
            data["chunk_id"] = chunk_id

            # 计算 token 数。
            tokens = len(self.lightrag.tokenizer.encode(formatted_chunk_content))

            # 根据配置使用完整路径或文件名。
            file_ref = self._get_file_reference(file_path)

            # 构建 LightRAG 标准 chunk 格式。
            chunks[chunk_id] = {
                "content": formatted_chunk_content,  # Now uses the templated content
                "tokens": tokens,
                "full_doc_id": doc_id,
                "chunk_order_index": chunk_order_index,
                "file_path": file_ref,
                "llm_cache_list": [],  # LightRAG will populate this field
                # 多模态专用元数据。
                "is_multimodal": True,
                "modal_entity_name": entity_info["entity_name"],
                "original_type": data["content_type"],
                "page_idx": data["item_info"].get("page_idx", 0),
            }

        self.logger.debug(
            f"Converted {len(chunks)} multimodal items to multimodal chunks format"
        )
        return chunks

    def _apply_chunk_template(
        self, content_type: str, original_item: Dict[str, Any], description: str
    ) -> str:
        """
        Apply the appropriate chunk template based on content type

        Args:
            content_type: Type of content (image, table, equation, generic)
            original_item: Original multimodal item data
            description: Enhanced description generated by the processor

        Returns:
            Formatted chunk content using the appropriate template
        """
        from raganything.prompt import PROMPTS

        try:
            if content_type == "image":
                image_path = original_item.get("img_path", "")
                captions = normalize_caption_list(
                    original_item.get(
                        "image_caption", original_item.get("img_caption", [])
                    )
                )
                footnotes = normalize_caption_list(
                    original_item.get(
                        "image_footnote", original_item.get("img_footnote", [])
                    )
                )
                section_path = original_item.get("_section_path", "")
                neighbor_text = original_item.get("_neighbor_text", "")

                return PROMPTS["image_chunk"].format(
                    section_path=section_path if section_path else "None",
                    neighbor_text=neighbor_text if neighbor_text else "None",
                    image_path=image_path,
                    captions=", ".join(captions) if captions else "None",
                    footnotes=", ".join(footnotes) if footnotes else "None",
                    enhanced_caption=description,
                )

            elif content_type == "table":
                table_img_path = original_item.get("img_path", "")
                table_caption = normalize_caption_list(
                    original_item.get("table_caption", [])
                )
                table_body = format_table_body(get_table_body(original_item))
                table_footnote = normalize_caption_list(
                    original_item.get("table_footnote", [])
                )

                return PROMPTS["table_chunk"].format(
                    table_img_path=table_img_path,
                    table_caption=", ".join(table_caption) if table_caption else "None",
                    table_body=table_body,
                    table_footnote=", ".join(table_footnote)
                    if table_footnote
                    else "None",
                    enhanced_caption=description,
                )

            elif content_type == "equation":
                equation_text, equation_format = get_equation_text_and_format(
                    original_item
                )

                return PROMPTS["equation_chunk"].format(
                    equation_text=equation_text,
                    equation_format=equation_format,
                    enhanced_caption=description,
                )

            else:  # generic or unknown types
                content = str(original_item.get("content", original_item))

                return PROMPTS["generic_chunk"].format(
                    content_type=content_type.title(),
                    content=content,
                    enhanced_caption=description,
                )

        except Exception as e:
            self.logger.warning(
                f"Error applying chunk template for {content_type}: {e}"
            )
            # 模板失败时回退为仅使用描述文本。
            return description

    async def _store_chunks_to_lightrag_storage_type_aware(
        self, chunks: Dict[str, Any]
    ):
        """Store chunks to storage"""
        try:
            # 写入 text_chunks 存储，extract_entities 需要该数据。
            await self.lightrag.text_chunks.upsert(chunks)

            # 写入 chunk 向量库以支持检索。
            await self.lightrag.chunks_vdb.upsert(chunks)

            self.logger.debug(f"Stored {len(chunks)} multimodal chunks to storage")

        except Exception as e:
            self.logger.error(f"Error storing chunks to storage: {e}")
            raise

    async def _store_multimodal_main_entities(
        self,
        multimodal_data_list: List[Dict[str, Any]],
        lightrag_chunks: Dict[str, Any],
        file_path: str,
        doc_id: str = None,
    ):
        """
        Store multimodal main entities to entities_vdb and full_entities.
        This ensures that entities like "TableName (table)" are properly indexed.

        Args:
            multimodal_data_list: List of processed multimodal data with entity info
            lightrag_chunks: Chunks in LightRAG format (already formatted with templates)
            file_path: File path for the entities
            doc_id: Document ID for full_entities storage
        """
        if not multimodal_data_list:
            return

        # 为所有多模态主实体创建 entities_vdb 条目。
        entities_to_store = {}

        # 根据配置使用完整路径或文件名。
        file_ref = self._get_file_reference(file_path)

        for data in multimodal_data_list:
            entity_info = data["entity_info"]
            entity_name = entity_info["entity_name"]
            description = data["description"]
            content_type = data["content_type"]
            original_item = data["original_item"]

            # 应用相同 chunk 模板以获得格式化内容。
            formatted_chunk_content = self._apply_chunk_template(
                content_type, original_item, description
            )

            # 使用格式化内容生成 chunk_id，与 _convert_to_lightrag_chunks 保持一致。
            chunk_id = compute_mdhash_id(formatted_chunk_content, prefix="chunk-")

            # 使用 LightRAG 标准格式生成 entity_id。
            entity_id = compute_mdhash_id(entity_name, prefix="ent-")

            # 创建 LightRAG 格式的实体数据。
            entity_data = {
                "entity_name": entity_name,
                "entity_type": entity_info.get("entity_type", content_type),
                "content": entity_info.get("summary", description),
                "source_id": chunk_id,
                "file_path": file_ref,
            }

            entities_to_store[entity_id] = entity_data

        if entities_to_store:
            try:
                # 将实体写入知识图谱。
                for entity_id, entity_data in entities_to_store.items():
                    entity_name = entity_data["entity_name"]

                    # 创建知识图谱节点数据。
                    node_data = {
                        "entity_id": entity_name,
                        "entity_type": entity_data["entity_type"],
                        "description": entity_data["content"],
                        "source_id": entity_data["source_id"],
                        "file_path": entity_data["file_path"],
                        "created_at": int(time.time()),
                    }

                    # 写入知识图谱。
                    await self.lightrag.chunk_entity_relation_graph.upsert_node(
                        entity_name, node_data
                    )

                # 写入 entities_vdb。
                await self.lightrag.entities_vdb.upsert(entities_to_store)
                await self.lightrag.entities_vdb.index_done_callback()

                # 新增：将多模态主实体写入 full_entities 存储。
                if doc_id and self.lightrag.full_entities:
                    await self._store_multimodal_entities_to_full_entities(
                        entities_to_store, doc_id
                    )

                self.logger.debug(
                    f"Stored {len(entities_to_store)} multimodal main entities to knowledge graph, entities_vdb, and full_entities"
                )

            except Exception as e:
                self.logger.error(f"Error storing multimodal main entities: {e}")
                raise

    async def _store_multimodal_entities_to_full_entities(
        self, entities_to_store: Dict[str, Any], doc_id: str
    ):
        """
        Store multimodal main entities to full_entities storage.

        Args:
            entities_to_store: Dictionary of entities to store
            doc_id: Document ID for grouping entities
        """
        try:
            # 获取当前文档的 full_entities 数据。
            current_doc_entities = await self.lightrag.full_entities.get_by_id(doc_id)

            if current_doc_entities is None:
                # 创建新的文档条目。
                entity_names = [
                    entity_data["entity_name"]
                    for entity_data in entities_to_store.values()
                ]
                doc_entities_data = {
                    "entity_names": entity_names,
                    "count": len(entity_names),
                    "update_time": int(time.time()),
                }
            else:
                # 更新已有文档条目，同时保留正文流水线写入的元数据字段。
                existing_entity_names = list(
                    current_doc_entities.get("entity_names", [])
                )
                seen_entity_names = set(existing_entity_names)

                for entity_data in entities_to_store.values():
                    entity_name = entity_data["entity_name"]
                    if entity_name not in seen_entity_names:
                        existing_entity_names.append(entity_name)
                        seen_entity_names.add(entity_name)

                doc_entities_data = {
                    **current_doc_entities,
                    "entity_names": existing_entity_names,
                    "count": len(existing_entity_names),
                    "update_time": int(time.time()),
                }

            # 写入更新后的数据。
            await self.lightrag.full_entities.upsert({doc_id: doc_entities_data})
            await self.lightrag.full_entities.index_done_callback()

            self.logger.debug(
                f"Added {len(entities_to_store)} multimodal main entities to full_entities for doc {doc_id}"
            )

        except Exception as e:
            self.logger.error(
                f"Error storing multimodal entities to full_entities: {e}"
            )
            raise

    async def _batch_extract_entities_lightrag_style_type_aware(
        self, lightrag_chunks: Dict[str, Any]
    ) -> List[Tuple]:
        """Use LightRAG's extract_entities for batch entity relation extraction"""
        from lightrag.kg.shared_storage import (
            get_namespace_data,
            get_pipeline_status_lock,
        )
        from lightrag.operate import extract_entities

        # 获取 pipeline 状态，与 LightRAG 保持一致。
        pipeline_status = await get_namespace_data("pipeline_status")
        pipeline_status_lock = get_pipeline_status_lock()

        # 直接使用 LightRAG 的 extract_entities。
        chunk_results = await extract_entities(
            chunks=lightrag_chunks,
            global_config=self.lightrag.__dict__,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            llm_response_cache=self.lightrag.llm_response_cache,
            text_chunks_storage=self.lightrag.text_chunks,
        )

        self.logger.info(
            f"Extracted entities from {len(lightrag_chunks)} multimodal chunks"
        )
        return chunk_results

    async def _batch_add_belongs_to_relations_type_aware(
        self, chunk_results: List[Tuple], multimodal_data_list: List[Dict[str, Any]]
    ) -> List[Tuple]:
        """Add belongs_to relations for multimodal entities"""
        # 创建 chunk_id 到 modal_entity_name 的映射。
        chunk_to_modal_entity = {}
        chunk_to_file_path = {}

        for data in multimodal_data_list:
            description = data["description"]
            content_type = data["content_type"]
            original_item = data["original_item"]

            # 使用与 _convert_to_lightrag_chunks_type_aware 相同的模板格式。
            formatted_chunk_content = self._apply_chunk_template(
                content_type, original_item, description
            )
            chunk_id = compute_mdhash_id(formatted_chunk_content, prefix="chunk-")

            chunk_to_modal_entity[chunk_id] = data["entity_info"]["entity_name"]
            chunk_to_file_path[chunk_id] = data.get("file_path", "multimodal_content")

        enhanced_chunk_results = []
        belongs_to_count = 0

        for maybe_nodes, maybe_edges in chunk_results:
            # 查找当前 chunk 对应的 modal_entity_name。
            chunk_id = None
            for nodes_dict in maybe_nodes.values():
                if nodes_dict:
                    chunk_id = nodes_dict[0].get("source_id")
                    break

            if chunk_id and chunk_id in chunk_to_modal_entity:
                modal_entity_name = chunk_to_modal_entity[chunk_id]
                file_path = chunk_to_file_path.get(chunk_id, "multimodal_content")

                # 为所有抽取出的实体添加 belongs_to 关系。
                for entity_name in maybe_nodes.keys():
                    if entity_name != modal_entity_name:  # Avoid self-relation
                        belongs_to_relation = {
                            "src_id": entity_name,
                            "tgt_id": modal_entity_name,
                            "description": f"Entity {entity_name} belongs to {modal_entity_name}",
                            "keywords": "belongs_to,part_of,contained_in",
                            "source_id": chunk_id,
                            "weight": 10.0,
                            "file_path": file_path,
                        }

                        # 添加到 maybe_edges。
                        edge_key = (entity_name, modal_entity_name)
                        if edge_key not in maybe_edges:
                            maybe_edges[edge_key] = []
                        maybe_edges[edge_key].append(belongs_to_relation)
                        belongs_to_count += 1

            enhanced_chunk_results.append((maybe_nodes, maybe_edges))

        self.logger.info(
            f"Added {belongs_to_count} belongs_to relations for multimodal entities"
        )
        return enhanced_chunk_results

    async def _batch_merge_lightrag_style_type_aware(
        self, enhanced_chunk_results: List[Tuple], file_path: str, doc_id: str = None,
        *, preserve_document_index: bool = False,
    ):
        """Use LightRAG's merge_nodes_and_edges for batch merge"""
        from lightrag.kg.shared_storage import (
            get_namespace_data,
            get_pipeline_status_lock,
        )
        from lightrag.operate import merge_nodes_and_edges

        pipeline_status = await get_namespace_data("pipeline_status")
        pipeline_status_lock = get_pipeline_status_lock()

        # 根据配置使用完整路径或文件名。
        file_ref = self._get_file_reference(file_path)

        merge = merge_nodes_and_edges
        if preserve_document_index:
            from functools import partial
            from raganything_chart.native import merge_chart_results

            merge = partial(merge_chart_results, merge_nodes_and_edges)
        await merge(
            chunk_results=enhanced_chunk_results,
            knowledge_graph_inst=self.lightrag.chunk_entity_relation_graph,
            entity_vdb=self.lightrag.entities_vdb,
            relationships_vdb=self.lightrag.relationships_vdb,
            global_config=self.lightrag.__dict__,
            full_entities_storage=self.lightrag.full_entities,
            full_relations_storage=self.lightrag.full_relations,
            doc_id=doc_id,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            llm_response_cache=self.lightrag.llm_response_cache,
            entity_chunks_storage=self.lightrag.entity_chunks,
            relation_chunks_storage=self.lightrag.relation_chunks,
            current_file_number=1,
            total_files=1,
            file_path=file_ref,
        )

        await self.lightrag._insert_done()

    async def _update_doc_status_with_chunks_type_aware(
        self, doc_id: str, chunk_ids: List[str]
    ):
        """Update document status with multimodal chunks"""
        try:
            # 获取当前文档状态。
            current_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)

            if current_doc_status:
                existing_chunks_list = current_doc_status.get("chunks_list", [])
                existing_chunks_count = current_doc_status.get("chunks_count", 0)

                # 将多模态 chunk 加入标准 chunks_list。
                updated_chunks_list = existing_chunks_list + chunk_ids
                updated_chunks_count = existing_chunks_count + len(chunk_ids)

                # 用整合后的 chunk 列表更新文档状态。
                await self.lightrag.doc_status.upsert(
                    {
                        doc_id: {
                            **current_doc_status,  # Keep existing fields
                            "chunks_list": updated_chunks_list,  # Integrated chunks list
                            "chunks_count": updated_chunks_count,  # Updated total count
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                        }
                    }
                )

                # 确保 doc_status 更新持久化到磁盘。
                await self.lightrag.doc_status.index_done_callback()

                self.logger.info(
                    f"Updated doc_status: added {len(chunk_ids)} multimodal chunks to standard chunks_list "
                    f"(total chunks: {updated_chunks_count})"
                )

        except Exception as e:
            self.logger.warning(
                f"Error updating doc_status with multimodal chunks: {e}"
            )

    async def _mark_multimodal_processing_complete(self, doc_id: str):
        """Mark multimodal content processing as complete in the document status."""
        try:
            current_doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
            if current_doc_status:
                final_status = current_doc_status.get("status") or DocStatus.PROCESSED
                if final_status != DocStatus.FAILED:
                    final_status = DocStatus.PROCESSED
                update_payload = {
                    **current_doc_status,
                    "status": final_status,
                    "multimodal_processed": True,
                    "updated_at": self._current_doc_status_timestamp(),
                }
                try:
                    await self.lightrag.doc_status.upsert({doc_id: update_payload})
                except Exception as exc:
                    # 旧版 LightRAG 会拒绝 multimodal_processed 等未知 doc_status 字段。
                    # 此时回退为兼容 schema 的纯状态更新，确保纯图片和多模态文档仍能完成。
                    self.logger.debug(
                        "Falling back to schema-compatible doc_status update for %s: %s",
                        doc_id,
                        exc,
                    )
                    fallback_payload = {
                        **current_doc_status,
                        "status": final_status,
                        "updated_at": self._current_doc_status_timestamp(),
                    }
                    await self.lightrag.doc_status.upsert({doc_id: fallback_payload})
                    await self._set_multimodal_status_record(doc_id, True)
                await self.lightrag.doc_status.index_done_callback()
                self.logger.debug(
                    f"Marked multimodal content processing as complete for document {doc_id}"
                )
        except Exception as e:
            self.logger.warning(
                f"Error marking multimodal processing as complete for document {doc_id}: {e}"
            )

    async def is_document_fully_processed(self, doc_id: str) -> bool:
        """
        Check if a document is fully processed (both text and multimodal content).

        Args:
            doc_id: Document ID to check

        Returns:
            bool: True if both text and multimodal content are processed
        """
        try:
            doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
            if not doc_status:
                return False

            text_processed = doc_status.get("status") == DocStatus.PROCESSED
            multimodal_processed = await self._get_multimodal_processed_flag(
                doc_id, doc_status
            )

            return text_processed and multimodal_processed

        except Exception as e:
            self.logger.error(
                f"Error checking document processing status for {doc_id}: {e}"
            )
            return False

    async def get_document_processing_status(self, doc_id: str) -> Dict[str, Any]:
        """
        Get detailed processing status for a document.

        Args:
            doc_id: Document ID to check

        Returns:
            Dict with processing status details
        """
        try:
            doc_status = await self.lightrag.doc_status.get_by_id(doc_id)
            if not doc_status:
                return {
                    "exists": False,
                    "text_processed": False,
                    "multimodal_processed": False,
                    "fully_processed": False,
                    "chunks_count": 0,
                }

            text_processed = doc_status.get("status") == DocStatus.PROCESSED
            multimodal_processed = await self._get_multimodal_processed_flag(
                doc_id, doc_status
            )
            fully_processed = text_processed and multimodal_processed

            return {
                "exists": True,
                "text_processed": text_processed,
                "multimodal_processed": multimodal_processed,
                "fully_processed": fully_processed,
                "chunks_count": doc_status.get("chunks_count", 0),
                "chunks_list": doc_status.get("chunks_list", []),
                "status": doc_status.get("status", ""),
                "updated_at": doc_status.get("updated_at", ""),
                "raw_status": doc_status,
            }

        except Exception as e:
            self.logger.error(
                f"Error getting document processing status for {doc_id}: {e}"
            )
            return {
                "exists": False,
                "error": str(e),
                "text_processed": False,
                "multimodal_processed": False,
                "fully_processed": False,
                "chunks_count": 0,
            }

    async def process_document_complete(
        self,
        file_path: str,
        output_dir: str = None,
        parse_method: str = None,
        display_stats: bool = None,
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        doc_id: str | None = None,
        file_name: str | None = None,
        **kwargs,
    ):
        """
        Complete document processing workflow

        Args:
            file_path: Path to the file to process
            output_dir: output directory (defaults to config.parser_output_dir)
            parse_method: Parse method (defaults to config.parse_method)
            display_stats: Whether to display content statistics (defaults to config.display_content_stats)
            split_by_character: Optional character to split the text by
            split_by_character_only: If True, split only by the specified character
            doc_id: Optional document ID, if not provided will be generated from content
            **kwargs: Additional parameters for parser (e.g., lang, device, start_page, end_page, formula, table, backend, source)
        """
        callback_manager = getattr(self, "callback_manager", None)
        doc_start_time = time.time()
        stage = "parse"
        file_name = file_name or self._get_file_reference(file_path)

        try:
            # 完整流程面向普通用户 API：初始化 -> 解析 -> 文本入库 -> 多模态入库 -> 更新状态。
            init_result = await self._ensure_lightrag_initialized()
            if not init_result or not init_result.get("success"):
                raise RuntimeError(
                    f"LightRAG initialization failed: {(init_result or {}).get('error', 'unknown error')}"
                )

            # 未提供参数时使用配置默认值。
            if output_dir is None:
                output_dir = self.config.parser_output_dir
            if parse_method is None:
                parse_method = self.config.parse_method
            if display_stats is None:
                display_stats = self.config.display_content_stats

            self.logger.info(f"Starting complete document processing: {file_path}")

            # 第一步：调用解析器得到 content_list，并生成或读取内容型 doc_id。
            content_list, content_based_doc_id = await self.parse_document(
                file_path, output_dir, parse_method, display_stats, **kwargs
            )

            # 调用方可指定 doc_id；未指定时使用解析内容生成的稳定 ID。
            if doc_id is None:
                doc_id = content_based_doc_id

            # 第二步：把纯文本和图片/表格/公式等多模态块拆开，分别走不同入库路径。
            text_content, multimodal_items = separate_content(content_list)

            # 注意：LightRAG 会在正文插入时创建 doc_status。若提前用同一 doc_id 注册，
            # 新文档可能被判定为重复；因此仅在“纯多模态、无正文”的场景提前建状态。
            if not text_content.strip():
                await self._upsert_doc_status(
                    doc_id,
                    file_name,
                    status=DocStatus.HANDLING,
                    error_msg="",
                )

            # 给多模态处理器设置完整 content_list，生成描述时可引用邻近正文上下文。
            if hasattr(self, "set_content_source_for_context") and multimodal_items:
                self.logger.info(
                    "Setting content source for context-aware multimodal processing..."
                )
                self.set_content_source_for_context(
                    content_list, self.config.content_format
                )

            # 第三步：先写入正文，让 LightRAG 建立文档、chunk 和基础索引。
            stage = "text_insert"
            if text_content.strip():
                if callback_manager is not None:
                    callback_manager.dispatch(
                        "on_text_insert_start",
                        file_path=file_name,
                        text_length=len(text_content),
                        doc_id=doc_id,
                    )
                insert_start = time.time()
                await insert_text_content(
                    self.lightrag,
                    input=text_content,
                    file_paths=file_name,
                    split_by_character=split_by_character,
                    split_by_character_only=split_by_character_only,
                    ids=doc_id,
                )
                await self._upsert_doc_status(
                    doc_id,
                    file_name,
                    status=DocStatus.HANDLING,
                    error_msg="",
                )
                if callback_manager is not None:
                    insert_duration = time.time() - insert_start
                    callback_manager.dispatch(
                        "on_text_insert_complete",
                        file_path=file_name,
                        duration_seconds=insert_duration,
                        doc_id=doc_id,
                    )
            else:
                # 变量 file_name 已在解析前解析好，因此 doc_status 可提前初始化。
                pass

            # 第四步：把多模态内容转为可检索文本描述、实体和图谱节点。
            stage = "multimodal"
            if multimodal_items:
                await self._process_multimodal_content(
                    multimodal_items, file_name, doc_id
                )
            else:
                # 没有多模态块时也标记完成，避免后续状态检查误以为还未处理。
                await self._mark_multimodal_processing_complete(doc_id)
                self.logger.debug(
                    f"No multimodal content found in document {doc_id}, "
                    "marked multimodal processing as complete",
                )

        except Exception as exc:
            if doc_id is not None:
                try:
                    await self._upsert_doc_status(
                        doc_id,
                        file_name,
                        status=DocStatus.FAILED,
                        error_msg=str(exc),
                    )
                except Exception as status_exc:
                    self.logger.debug(
                        f"Failed to persist doc_status error state for {doc_id}: {status_exc}"
                    )
            if callback_manager is not None:
                callback_manager.dispatch(
                    "on_document_error",
                    file_path=str(file_path),
                    doc_id=doc_id,
                    stage=stage,
                    error=exc,
                )
            raise

        self.logger.info(f"Document {file_path} processing complete!")
        if callback_manager is not None:
            duration = time.time() - doc_start_time
            callback_manager.dispatch(
                "on_document_complete",
                file_path=str(file_path),
                doc_id=doc_id,
                duration_seconds=duration,
            )

    async def process_document_complete_lightrag_api(
        self,
        file_path: str,
        output_dir: str = None,
        parse_method: str = None,
        display_stats: bool = None,
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        doc_id: str | None = None,
        scheme_name: str | None = None,
        parser: str | None = None,
        **kwargs,
    ):
        """
        API exclusively for LightRAG calls: Complete document processing workflow

        Args:
            file_path: Path to the file to process
            output_dir: output directory (defaults to config.parser_output_dir)
            parse_method: Parse method (defaults to config.parse_method)
            display_stats: Whether to display content statistics (defaults to config.display_content_stats)
            split_by_character: Optional character to split the text by
            split_by_character_only: If True, split only by the specified character
            doc_id: Optional document ID, if not provided will be generated from content
            **kwargs: Additional parameters for parser (e.g., lang, device, start_page, end_page, formula, table, backend, source)
        """
        # 这个 LightRAG 专用入口会维护 pipeline_status，防止后台扫描与当前写入互相干扰。
        # 引用路径仍遵循 use_full_path 配置。
        file_name = self._get_file_reference(file_path)
        doc_pre_id = f"doc-pre-{file_name}"
        pipeline_status = None
        pipeline_status_lock = None
        current_doc_status = {}  # initialised here so the except block can always unpack it

        async def mark_initialization_failed(error_msg: str) -> None:
            """Persist init failures when LightRAG doc_status is already available."""
            lightrag = getattr(self, "lightrag", None)
            doc_status = getattr(lightrag, "doc_status", None)
            if doc_status is None:
                self.logger.error(
                    "LightRAG initialization failed before doc_status was available; "
                    f"unable to persist failed status for {file_path}"
                )
                return

            try:
                existing_status = await doc_status.get_by_id(doc_pre_id)
                failed_status = {
                    "status": DocStatus.FAILED,
                    "content": "",
                    "error_msg": error_msg,
                    "content_summary": "",
                    "multimodal_content": [],
                    "scheme_name": scheme_name,
                    "content_length": 0,
                    "created_at": "",
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                    "file_path": file_name,
                }
                if existing_status:
                    failed_status = {
                        **existing_status,
                        "status": DocStatus.FAILED,
                        "error_msg": error_msg,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                    }
                await doc_status.upsert({doc_pre_id: failed_status})
                await doc_status.index_done_callback()
            except Exception as status_error:
                self.logger.error(
                    f"Failed to persist initialization failure status for {file_path}: "
                    f"{status_error}"
                )

        if parser:
            self.config.parser = parser

        try:
            # 只有 LightRAG 初始化成功后，doc_status 和 pipeline_status 才可安全访问。
            result = await self._ensure_lightrag_initialized()
            if not result or not result.get("success"):
                error_msg = (result or {}).get("error", "unknown error")
                self.logger.error(
                    f"LightRAG initialization failed: {error_msg}; "
                    f"skipping document processing for {file_path}"
                )
                await mark_initialization_failed(str(error_msg))
                return False

            # 未提供参数时使用配置默认值。
            if output_dir is None:
                output_dir = self.config.parser_output_dir
            if parse_method is None:
                parse_method = self.config.parse_method
            if display_stats is None:
                display_stats = self.config.display_content_stats

            self.logger.info(f"Starting complete document processing: {file_path}")

            # 初始化文档状态。
            current_doc_status = await self.lightrag.doc_status.get_by_id(doc_pre_id)
            if not current_doc_status:
                await self.lightrag.doc_status.upsert(
                    {
                        doc_pre_id: {
                            "status": DocStatus.READY,
                            "content": "",
                            "error_msg": "",
                            "content_summary": "",
                            "multimodal_content": [],
                            "scheme_name": scheme_name,
                            "content_length": 0,
                            "created_at": "",
                            "updated_at": "",
                            "file_path": file_name,
                        }
                    }
                )
                current_doc_status = await self.lightrag.doc_status.get_by_id(
                    doc_pre_id
                )

            from lightrag.kg.shared_storage import (
                get_namespace_data,
                get_pipeline_status_lock,
            )

            pipeline_status = await get_namespace_data("pipeline_status")
            pipeline_status_lock = get_pipeline_status_lock()

            # 处理期间暂停自动扫描，避免 LightRAG 后台扫描和当前写入相互干扰。
            async with pipeline_status_lock:
                pipeline_status.update({"scan_disabled": True})
                pipeline_status["history_messages"].append("Now is not allowed to scan")

            await self.lightrag.doc_status.upsert(
                {
                    doc_pre_id: {
                        **current_doc_status,
                        "status": DocStatus.HANDLING,
                        "error_msg": "",
                    }
                }
            )

            content_list = []
            content_based_doc_id = ""

            try:
                # 第一步：解析文档；解析异常会写回 doc_status 并提前结束。
                content_list, content_based_doc_id = await self.parse_document(
                    file_path, output_dir, parse_method, display_stats, **kwargs
                )
            except MineruExecutionError as e:
                if isinstance(e.error_msg, list):
                    error_message = "\n".join(str(m) for m in e.error_msg)
                else:
                    error_message = str(e.error_msg)
                await self.lightrag.doc_status.upsert(
                    {
                        doc_pre_id: {
                            **current_doc_status,
                            "status": DocStatus.FAILED,
                            "error_msg": error_message,
                        }
                    }
                )
                self.logger.info(
                    f"Error processing document {file_path}: MineruExecutionError"
                )
                return False
            except Exception as e:
                await self.lightrag.doc_status.upsert(
                    {
                        doc_pre_id: {
                            **current_doc_status,
                            "status": DocStatus.FAILED,
                            "error_msg": str(e),
                        }
                    }
                )
                self.logger.info(f"Error processing document {file_path}: {str(e)}")
                return False

            # 调用方可指定 doc_id；未指定时使用内容签名生成的稳定 ID。
            if doc_id is None:
                doc_id = content_based_doc_id

            await self._upsert_doc_status(
                doc_id,
                file_name,
                scheme_name=scheme_name,
                status=DocStatus.HANDLING,
                error_msg="",
            )

            # 第二步：拆分正文和多模态块，正文入库时可携带 multimodal_content 元数据。
            text_content, multimodal_items = separate_content(content_list)

            # 给多模态处理器设置完整 content_list，生成描述时可引用邻近正文上下文。
            if hasattr(self, "set_content_source_for_context") and multimodal_items:
                self.logger.info(
                    "Setting content source for context-aware multimodal processing..."
                )
                self.set_content_source_for_context(
                    content_list, self.config.content_format
                )

            # 第三步：通过兼容包装调用 LightRAG ainsert，支持新旧 LightRAG 参数签名。
            if text_content.strip():
                await insert_text_content_with_multimodal_content(
                    self.lightrag,
                    input=text_content,
                    multimodal_content=multimodal_items,
                    file_paths=file_name,
                    split_by_character=split_by_character,
                    split_by_character_only=split_by_character_only,
                    ids=doc_id,
                    scheme_name=scheme_name,
                )

            self.logger.info(f"Document {file_path} processing completed successfully")
            return True

        except Exception as e:
            self.logger.error(f"Error processing document {file_path}: {str(e)}")
            self.logger.debug("Exception details:", exc_info=True)

            # 将文档状态更新为失败。
            await self.lightrag.doc_status.upsert(
                {
                    doc_pre_id: {
                        **current_doc_status,
                        "status": DocStatus.FAILED,
                        "error_msg": str(e),
                    }
                }
            )
            await self.lightrag.doc_status.index_done_callback()

            # 失败时恢复扫描开关，并把错误同步到 pipeline_status。
            if pipeline_status_lock and pipeline_status:
                try:
                    async with pipeline_status_lock:
                        pipeline_status.update({"scan_disabled": False})
                        error_msg = (
                            f"RAGAnything processing failed for {file_name}: {str(e)}"
                        )
                        pipeline_status["latest_message"] = error_msg
                        pipeline_status["history_messages"].append(error_msg)
                        pipeline_status["history_messages"].append(
                            "Now is allowed to scan"
                        )
                except Exception as pipeline_update_error:
                    self.logger.error(
                        f"Failed to update pipeline status: {pipeline_update_error}"
                    )

            return False

        finally:
            if pipeline_status_lock is not None and pipeline_status is not None:
                try:
                    async with pipeline_status_lock:
                        pipeline_status.update({"scan_disabled": False})
                        pipeline_status["latest_message"] = (
                            f"RAGAnything processing completed for {file_name}"
                        )
                        pipeline_status["history_messages"].append(
                            f"RAGAnything processing completed for {file_name}"
                        )
                        pipeline_status["history_messages"].append(
                            "Now is allowed to scan"
                        )
                except Exception as _finally_err:
                    self.logger.error(
                        f"Failed to update pipeline status in finally block: {_finally_err}"
                    )

    async def insert_content_list(
        self,
        content_list: List[Dict[str, Any]],
        file_path: str = "unknown_document",
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        doc_id: str | None = None,
        display_stats: bool = None,
    ):
        """
        Insert content list directly without document parsing

        Args:
            content_list: Pre-parsed content list containing text and multimodal items.
                         Each item should be a dictionary with the following structure:
                         - Text: {"type": "text", "text": "content", "page_idx": 0}
                         - Image: {"type": "image", "img_path": "/absolute/path/to/image.jpg",
                                  "image_caption": ["caption"], "image_footnote": ["note"], "page_idx": 1}
                         - Table: {"type": "table", "table_body": "markdown table",
                                  "table_caption": ["caption"], "table_footnote": ["note"], "page_idx": 2}
                         - Equation: {"type": "equation", "latex": "LaTeX formula",
                                     "text": "description", "page_idx": 3}
                         - Generic: {"type": "custom_type", "content": "any content", "page_idx": 4}
            file_path: Reference file path/name for citation (defaults to "unknown_document")
            split_by_character: Optional character to split the text by
            split_by_character_only: If True, split only by the specified character
            doc_id: Optional document ID, if not provided will be generated from content
            display_stats: Whether to display content statistics (defaults to config.display_content_stats)

        Note:
            - img_path must be an absolute path to the image file
            - page_idx represents the page number where the content appears (0-based indexing)
            - Items are processed in the order they appear in the list
        """
        callback_manager = getattr(self, "callback_manager", None)
        doc_start_time = time.time()

        # 直接插入入口用于外部解析器或测试：调用方已提供 content_list，因此跳过 parse_document。
        # 仍然需要先初始化 LightRAG，后续才能写入文本和多模态索引。
        init_result = await self._ensure_lightrag_initialized()
        if not init_result or not init_result.get("success"):
            raise RuntimeError(
                f"LightRAG initialization failed: {(init_result or {}).get('error', 'unknown error')}"
            )

        # 未提供参数时使用配置默认值。
        if display_stats is None:
            display_stats = self.config.display_content_stats

        self.logger.info(
            f"Starting direct content list insertion for: {file_path} ({len(content_list)} items)"
        )

        # 未指定 doc_id 时，沿用内容签名生成策略，保证与 parse_document 路径一致。
        if doc_id is None:
            doc_id = self._generate_content_based_doc_id(content_list)

        file_ref = self._get_file_reference(file_path)

        # 按需显示内容统计。
        if display_stats:
            self.logger.info("\nContent Information:")
            self.logger.info(f"* Total blocks in content_list: {len(content_list)}")

            # 按类型统计内容块数量。
            block_types: Dict[str, int] = {}
            for block in content_list:
                if isinstance(block, dict):
                    block_type = block.get("type", "unknown")
                    if isinstance(block_type, str):
                        block_types[block_type] = block_types.get(block_type, 0) + 1

            self.logger.info("* Content block types:")
            for block_type, count in block_types.items():
                self.logger.info(f"  - {block_type}: {count}")

        # 第一步：复用统一拆分逻辑，保证直接插入和文件解析后的入库行为一致。
        text_content, multimodal_items = separate_content(content_list)

        # 注意：LightRAG 会在正文插入时创建 doc_status。若提前用同一 doc_id 注册，
        # 新内容可能被判定为重复；因此仅在“纯多模态、无正文”的场景提前建状态。
        if not text_content.strip():
            await self._upsert_doc_status(
                doc_id,
                file_ref,
                status=DocStatus.HANDLING,
                error_msg="",
            )

        # 给多模态处理器设置完整 content_list，生成描述时可引用邻近正文上下文。
        if hasattr(self, "set_content_source_for_context") and multimodal_items:
            self.logger.info(
                "Setting content source for context-aware multimodal processing..."
            )
            self.set_content_source_for_context(
                content_list, self.config.content_format
            )

        # 第二步：写入正文并让 LightRAG 创建基础检索索引。
        if text_content.strip():
            if callback_manager is not None:
                callback_manager.dispatch(
                    "on_text_insert_start",
                    file_path=file_ref,
                    text_length=len(text_content),
                    doc_id=doc_id,
                )
            insert_start = time.time()
            await insert_text_content(
                self.lightrag,
                input=text_content,
                file_paths=file_ref,
                split_by_character=split_by_character,
                split_by_character_only=split_by_character_only,
                ids=doc_id,
            )
            await self._upsert_doc_status(
                doc_id,
                file_ref,
                status=DocStatus.HANDLING,
                error_msg="",
            )
            if callback_manager is not None:
                insert_duration = time.time() - insert_start
                callback_manager.dispatch(
                    "on_text_insert_complete",
                    file_path=file_ref,
                    duration_seconds=insert_duration,
                    doc_id=doc_id,
                )
        else:
            # 变量 file_ref 已在插入前解析好，因此 doc_status 可提前初始化。
            pass

        # 第三步：写入多模态描述、实体和图谱关系；没有多模态时直接标记完成。
        if multimodal_items:
            await self._process_multimodal_content(multimodal_items, file_ref, doc_id)
        else:
            # 没有多模态块时也标记完成，避免状态检查误以为还在等待多模态阶段。
            await self._mark_multimodal_processing_complete(doc_id)
            self.logger.debug(
                f"No multimodal content found in document {doc_id}, marked multimodal processing as complete"
            )

        self.logger.info(f"Content list insertion complete for: {file_path}")
        if callback_manager is not None:
            duration = time.time() - doc_start_time
            callback_manager.dispatch(
                "on_document_complete",
                file_path=file_path,
                doc_id=doc_id,
                duration_seconds=duration,
            )
