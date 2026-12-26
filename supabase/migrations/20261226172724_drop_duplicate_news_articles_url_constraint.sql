-- ============================================================
-- news_articles: drop the duplicate (stock_id, url) unique constraint,
-- plus two redundant single-column indexes
-- ============================================================
-- The hosted database has two identical UNIQUE (stock_id, url) constraints:
--   news_articles_stock_url_key     added by 20261026120000_news_articles_provider
--   news_articles_stock_id_url_key  Postgres's default name; added outside these
--                                   migrations
-- Keep news_articles_stock_id_url_key and drop news_articles_stock_url_key.
--
-- A database built from these migrations alone (e.g. the local copy) never got
-- news_articles_stock_id_url_key, so it is created first if missing. Otherwise
-- that database would be left with no (stock_id, url) constraint, and
-- ingest_finnhub_news.py's upsert (on_conflict "stock_id,url") needs one.

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1
    FROM pg_constraint
    WHERE conrelid = 'public.news_articles'::regclass
      AND conname = 'news_articles_stock_id_url_key'
  ) THEN
    ALTER TABLE public.news_articles
      ADD CONSTRAINT news_articles_stock_id_url_key UNIQUE (stock_id, url);
  END IF;
END $$;

ALTER TABLE public.news_articles
  DROP CONSTRAINT IF EXISTS news_articles_stock_url_key;

-- Redundant single-column indexes, already dropped on the hosted database.
-- Their leading column is covered by other indexes:
--   news_sentiment.news_id  by UNIQUE (news_id, model_name)
--   news_articles.stock_id  by news_articles_stock_id_url_key (stock_id, url)
--                           and idx_news_articles_stock_published (stock_id, published_at)
DROP INDEX IF EXISTS public.idx_news_sentiment_news_id;
DROP INDEX IF EXISTS public.idx_news_articles_stock_id;
