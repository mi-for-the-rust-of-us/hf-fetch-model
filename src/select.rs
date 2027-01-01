// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which `.safetensors` files of a repository hold its model, and which are
//! extra: another precision, a second copy, or not part of the pipeline.
//!
//! Adding up every `.safetensors` file of a repository counts some models two
//! or three times. The rules here follow what the Python libraries read:
//! `transformers` (a shard index, a `variant`) and `diffusers` (a
//! `model_index.json`, one folder per component).
//!
//! Everything in this module is pure: a listing and the parsed index files
//! go in, a [`Selection`] comes out. Callers fetch the index files, from the
//! Hub or from the cache, after [`index_files_needed`] says which ones the
//! file names leave open.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::FetchError;
use crate::inspect::{LeftOutFile, LeftOutReason};

/// The file name of the shard index a sharded `transformers` model ships at
/// its repository root.
pub(crate) const SHARD_INDEX_FILENAME: &str = "model.safetensors.index.json";

/// The file that makes a repository a `diffusers` pipeline.
pub(crate) const PIPELINE_INDEX_FILENAME: &str = "model_index.json";

/// The weight-file stems `transformers` and `diffusers` load by name.
const WEIGHT_STEMS: [&str; 2] = ["diffusion_pytorch_model", "model"];

/// A `.safetensors` file name the loaders recognise as a model's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WeightName<'a> {
    /// One of [`WEIGHT_STEMS`].
    stem: &'static str,
    /// The variant, such as `fp16`; `None` for the plain file.
    variant: Option<&'a str>,
    /// Whether the variant follows the shard number
    /// (`model-00001-of-00002.fp16.safetensors`), the form `diffusers`
    /// deprecated in favour of `model.fp16-00001-of-00002.safetensors`.
    old_form: bool,
}

/// One `.safetensors` file of a listing, with its name taken apart.
#[derive(Debug, Clone, Copy)]
struct Entry<'a> {
    /// Path within the repository.
    path: &'a str,
    /// The folder part of `path`, empty at the root.
    dir: &'a str,
    /// Size in bytes, when known.
    size: Option<u64>,
    /// What the base name says, when it is a loader's weight name.
    weight: Option<WeightName<'a>>,
}

/// One component a `model_index.json` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Component {
    /// The component's name, which is also its folder's.
    pub(crate) name: String,
    /// Whether it is a model with weights, as opposed to a tokenizer, a
    /// scheduler or a processor, or a slot left empty (`[null, null]`).
    pub(crate) has_weights: bool,
    /// The weight name its library loads, one of [`WEIGHT_STEMS`]; `None`
    /// for a library other than `transformers` and `diffusers`.
    pub(crate) stem: Option<&'static str>,
}

/// What `diffusers` reads from a `model_index.json` to choose files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Pipeline {
    /// The components it names, in name order.
    pub(crate) components: Vec<Component>,
    /// Files it asks loaders to skip (`_ignore_files`).
    pub(crate) ignore_files: Vec<String>,
}

/// What the index files of a repository say, read by the caller.
#[derive(Debug, Clone, Default)]
pub(crate) struct Facts<'a> {
    /// The parsed `model_index.json`, when the repository has a readable one.
    pub(crate) pipeline: Option<Pipeline>,
    /// Shard names by index file path, for the paths
    /// [`index_files_needed`] asked for. The names are relative to the
    /// index's own folder, as the index writes them.
    pub(crate) index_shards: HashMap<String, Vec<String>>,
    /// The variant asked for, such as `fp16`; `None` for the plain files.
    pub(crate) variant: Option<&'a str>,
}

/// The `.safetensors` files to read, and those left out.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Selection {
    /// Paths to read, in name order.
    pub(crate) kept: Vec<String>,
    /// Files not read, in name order, each with the reason.
    pub(crate) left_out: Vec<LeftOutFile>,
    /// Folders that have no file of the variant asked for, whose other
    /// weights are read instead; `.` is the repository root.
    pub(crate) variant_missing: Vec<String>,
    /// Why `model_index.json` could not be read, when the repository has one
    /// and was treated as if it had none.
    pub(crate) pipeline_unread: Option<String>,
}

/// Splits a repository path into its folder (empty at the root) and its
/// base name.
fn split_path(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

/// `name` inside `dir`, where an empty `dir` is the repository root.
fn join_path(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        // BORROW: explicit .to_owned() for &str → owned String
        name.to_owned()
    } else {
        format!("{dir}/{name}")
    }
}

/// Whether `s` is one or more ASCII digits.
fn is_number(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Whether `s` is a shard suffix, such as `-00001-of-00002`.
fn is_shard_suffix(s: &str) -> bool {
    s.strip_prefix('-')
        .and_then(|rest| rest.split_once("-of-"))
        .is_some_and(|(index, total)| is_number(index) && is_number(total))
}

/// `s` without its trailing shard suffix, if it has one.
fn without_shard_suffix(s: &str) -> &str {
    if let Some((head, total)) = s.rsplit_once("-of-")
        && let Some((name, index)) = head.rsplit_once('-')
        && is_number(total)
        && is_number(index)
    {
        return name;
    }
    s
}

/// Whether `s` can be a variant's name.
///
/// `safetensors` is refused: the Qwen 3.5 repositories name their shards
/// `model.safetensors-00001-of-00002.safetensors`, which are plain weights.
fn is_variant_name(s: &str) -> bool {
    !s.is_empty() && !s.contains('.') && s != "safetensors"
}

/// Whether `variant` names another precision, or an `EMA` version, of the
/// plain weights, as `fp16`, `bf16`, `8bit` and `non_ema` do.
///
/// Any other word may name a part of the model, as `mtp` would in
/// `model.mtp.safetensors`, so its file is not taken for a copy.
fn is_weight_copy(variant: &str) -> bool {
    let v = variant.to_ascii_lowercase();
    // BORROW: explicit .as_str() instead of Deref coercion
    matches!(v.as_str(), "ema" | "non_ema")
        || v.strip_suffix("bit").is_some_and(is_number)
        || ["fp", "bf", "int", "nf"]
            .iter()
            .any(|kind| v.strip_prefix(kind).is_some_and(is_number))
}

/// Reads a base name as a loader's weight name, or `None` for any other
/// file, such as `adapter_model.safetensors` or `mtp.safetensors`.
fn parse_weight_name(base: &str) -> Option<WeightName<'_>> {
    let name = base.strip_suffix(".safetensors")?;
    WEIGHT_STEMS.into_iter().find_map(|stem| {
        let (variant, old_form) = parse_after_stem(name.strip_prefix(stem)?)?;
        Some(WeightName {
            stem,
            variant,
            old_form,
        })
    })
}

/// The variant in what follows a weight name's stem, and whether it is
/// written in the old form; `None` when this is not a weight name after all.
fn parse_after_stem(rest: &str) -> Option<(Option<&str>, bool)> {
    if rest.is_empty() || is_shard_suffix(rest) {
        return Some((None, false));
    }
    if let Some(body) = rest.strip_prefix('.') {
        let variant = without_shard_suffix(body);
        if variant == "safetensors" {
            return Some((None, false));
        }
        return is_variant_name(variant).then_some((Some(variant), false));
    }
    let (shard, variant) = rest.split_once('.')?;
    (is_shard_suffix(shard) && is_variant_name(variant)).then_some((Some(variant), true))
}

/// The `.safetensors` files of `listing`, taken apart.
fn entries(listing: &[(String, Option<u64>)]) -> Vec<Entry<'_>> {
    listing
        .iter()
        .filter(|(path, _)| path.ends_with(".safetensors"))
        .map(|(path, size)| {
            let (dir, base) = split_path(path);
            Entry {
                path,
                dir,
                size: *size,
                weight: parse_weight_name(base),
            }
        })
        .collect()
}

/// Whether `names` are exactly one complete set of
/// `<stem>-NNNNN-of-MMMMM.safetensors` shards, numbered `1` to `MMMMM` with
/// none missing or repeated.
///
/// Such a set is the only one `<stem>.safetensors.index.json` can name, so
/// the index need not be read. Anything else, such as a
/// `consolidated.safetensors`, or `openai/gpt-oss-20b`'s three shards
/// numbered `00000` to `00002` "of `00002`", is not a complete set.
fn is_complete_shard_set(stem: &str, names: &[&str]) -> bool {
    let mut total: Option<u32> = None;
    let mut seen = HashSet::new();
    // EXPLICIT: the loop carries the set's total and the indices seen so far;
    // an iterator chain would hide the early exits
    for name in names {
        let Some(numbers) = name
            .strip_prefix(stem)
            .and_then(|rest| rest.strip_prefix('-'))
            .and_then(|rest| rest.strip_suffix(".safetensors"))
        else {
            return false;
        };
        let Some((index, of)) = numbers.split_once("-of-") else {
            return false;
        };
        let (Ok(index), Ok(of)) = (index.parse::<u32>(), of.parse::<u32>()) else {
            return false;
        };
        if *total.get_or_insert(of) != of || index == 0 || index > of || !seen.insert(index) {
            return false;
        }
    }
    total.is_some_and(|t| usize::try_from(t).is_ok_and(|t| t == seen.len()))
}

/// The shard index files whose content decides which files of `listing` to
/// read, because the file names alone leave it open.
///
/// Reading an index only when needed matters: one can be large (27 MiB for
/// `nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4`).
pub(crate) fn index_files_needed(
    listing: &[(String, Option<u64>)],
    pipeline: Option<&Pipeline>,
) -> Vec<String> {
    // BORROW: explicit .as_str() instead of Deref coercion
    let listed: HashSet<&str> = listing.iter().map(|(path, _)| path.as_str()).collect();
    let files = entries(listing);
    if files.is_empty() {
        return Vec::new();
    }
    if pipeline.is_none() && listed.contains(SHARD_INDEX_FILENAME) {
        // The root index speaks for the whole repository (v0.14.3).
        let names: Vec<&str> = files.iter().map(|f| f.path).collect();
        return if is_complete_shard_set("model", &names) {
            Vec::new()
        } else {
            // BORROW: explicit .to_owned() for &str → owned String
            vec![SHARD_INDEX_FILENAME.to_owned()]
        };
    }

    let mut by_dir: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for file in &files {
        // Another precision beside the plain shards does not open the question.
        if !file
            .weight
            .and_then(|w| w.variant)
            .is_some_and(is_weight_copy)
        {
            by_dir
                .entry(file.dir)
                .or_default()
                .push(split_path(file.path).1);
        }
    }
    let mut needed = Vec::new();
    for (dir, names) in by_dir {
        if pipeline.is_some_and(|p| !dir.is_empty() && !p.names(dir)) {
            continue; // EXPLICIT: a folder the pipeline does not name is not read
        }
        for stem in WEIGHT_STEMS {
            let index = join_path(dir, &format!("{stem}.safetensors.index.json"));
            // BORROW: explicit .as_str() instead of Deref coercion
            if listed.contains(index.as_str()) && !is_complete_shard_set(stem, &names) {
                needed.push(index);
            }
        }
    }
    needed
}

impl Pipeline {
    /// Parses a `model_index.json`; `None` if it is not a `diffusers` one.
    ///
    /// As in `diffusers`, a component is any key but `_class_name` whose
    /// value is an array, and a pipeline must have a `_class_name`. Other
    /// projects use the same file name: `meituan-longcat/LongCat-Video`'s
    /// holds only a `model_name`, and says nothing about the files.
    ///
    /// # Errors
    ///
    /// Returns [`FetchError::SafetensorsHeader`] if the content is not a
    /// `JSON` object.
    pub(crate) fn parse(content: &str, repo_id: &str) -> Result<Option<Self>, FetchError> {
        let map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(content)
            .map_err(|e| FetchError::SafetensorsHeader {
                // BORROW: explicit .to_owned() for &str → owned String field
                filename: PIPELINE_INDEX_FILENAME.to_owned(),
                reason: format!("failed to parse pipeline index for {repo_id}: {e}"),
            })?;
        let ignore_files = map
            .get("_ignore_files")
            .and_then(serde_json::Value::as_array)
            .map(|files| {
                files
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    // BORROW: explicit .to_owned() for &str → owned String
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let mut components: Vec<Component> = map
            .iter()
            .filter(|(key, _)| !matches!(key.as_str(), "_class_name" | "_ignore_files"))
            .filter_map(|(key, value)| {
                let value = value.as_array()?;
                let class = value.get(1).and_then(serde_json::Value::as_str);
                let stem = match value.first().and_then(serde_json::Value::as_str) {
                    Some("transformers") => Some("model"),
                    Some("diffusers") => Some("diffusion_pytorch_model"),
                    Some(_) | None => None,
                };
                Some(Component {
                    // BORROW: explicit .clone() for owned String field
                    name: key.clone(),
                    has_weights: class.is_some_and(class_has_weights),
                    stem,
                })
            })
            .collect();
        if components.is_empty() || !map.contains_key("_class_name") {
            return Ok(None);
        }
        components.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Some(Self {
            components,
            ignore_files,
        }))
    }

    /// Whether `folder` is the folder of a component this pipeline names.
    fn names(&self, folder: &str) -> bool {
        self.components.iter().any(|c| c.name == folder)
    }
}

/// Whether a component of class `class` is a model, judged by the naming
/// `transformers` and `diffusers` share for the classes that have no weights.
fn class_has_weights(class: &str) -> bool {
    !["Tokenizer", "Scheduler", "Processor", "Extractor"]
        .iter()
        .any(|kind| class.contains(kind))
}

/// Files a rule leaves out, each with the reason.
type Exclusions<'a> = HashMap<&'a str, LeftOutReason>;

/// Adds `more` to `out`, unless that would leave no file to read: a rule
/// that would hide everything does not apply.
fn exclude<'a>(out: &mut Exclusions<'a>, files: &[Entry<'a>], more: Exclusions<'a>) {
    let some_left = files
        .iter()
        .any(|f| !out.contains_key(f.path) && !more.contains_key(f.path));
    if some_left {
        for (path, reason) in more {
            out.entry(path).or_insert(reason);
        }
    }
}

/// Chooses the `.safetensors` files of `listing` a loader would read.
///
/// `listing` is every file of the repository, as `(path, size)`; the other
/// formats are needed to see which component folders and index files exist.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `facts` asks for a variant no
/// file of the listing has.
pub(crate) fn select(
    listing: &[(String, Option<u64>)],
    facts: &Facts<'_>,
) -> Result<Selection, FetchError> {
    let files = entries(listing);
    check_variant(&files, facts.variant)?;

    let named = shards_named(&files, facts);
    let mut out = Exclusions::new();
    let usable = not_ignored(&mut out, &files, facts.pipeline.as_ref());
    let other_variants = other_variants(&usable, facts.variant, &named);
    exclude(&mut out, &files, other_variants);
    if let Some(pipeline) = &facts.pipeline {
        let extra = outside_pipeline(listing, &usable, pipeline);
        exclude(&mut out, &files, extra);
    }
    let unnamed = not_in_index(&files, facts, &named);
    exclude(&mut out, &files, unnamed);
    let copies = second_copies(&files);
    exclude(&mut out, &files, copies);

    Ok(finish(&files, &out, facts.variant))
}

/// Chooses the `.safetensors` files of `listing` a download should fetch.
///
/// Wider than [`select`] on purpose, because a file left out by mistake is a
/// model that does not load:
///
/// - no shard index is consulted. Many repositories keep real parts of the
///   model beside an index that does not name them, such as Kimi-Audio's
///   `whisper-large-v3/` or a root `mtp.safetensors`;
/// - in a pipeline, a standard weight name is fetched from any folder, as
///   `diffusers` downloads it, even from one `model_index.json` does not name.
///
/// `always_keep` tells the files the user asked for by name, which no rule
/// leaves out. `listing` holds only the files that pass the glob filters.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `variant` is given and no file
/// of the listing has it.
pub(crate) fn select_for_download(
    listing: &[(String, Option<u64>)],
    pipeline: Option<&Pipeline>,
    variant: Option<&str>,
    always_keep: impl Fn(&str) -> bool,
) -> Result<Selection, FetchError> {
    let files = entries(listing);
    check_variant(&files, variant)?;

    let mut out = Exclusions::new();
    let usable = not_ignored(&mut out, &files, pipeline);
    exclude(
        &mut out,
        &files,
        other_variants(&usable, variant, &HashSet::new()),
    );
    if let Some(pipeline) = pipeline {
        exclude(&mut out, &files, not_downloaded(&usable, pipeline));
    }
    exclude(&mut out, &files, second_copies(&files));
    out.retain(|path, _| !always_keep(path));

    Ok(finish(&files, &out, variant))
}

/// Whether [`select_for_download`] has to know the sizes of these files: only
/// a second copy is recognised by its size.
pub(crate) fn sizes_needed<'a>(mut paths: impl Iterator<Item = &'a str>) -> bool {
    paths.any(|path| {
        path.ends_with(".safetensors")
            && (path.starts_with("consolidated") || path.starts_with("original/"))
    })
}

/// Adds to `out` the files `_ignore_files` lists, and returns the others.
///
/// `diffusers` drops them before it looks at anything else, so an ignored
/// plain file does not hide its variant.
fn not_ignored<'a>(
    out: &mut Exclusions<'a>,
    files: &[Entry<'a>],
    pipeline: Option<&Pipeline>,
) -> Vec<Entry<'a>> {
    if let Some(pipeline) = pipeline {
        let ignored = files
            .iter()
            .filter(|f| pipeline.ignore_files.iter().any(|i| i == f.path))
            .map(|f| (f.path, LeftOutReason::NotInPipeline))
            .collect();
        exclude(out, files, ignored);
    }
    files
        .iter()
        .filter(|f| !out.contains_key(f.path))
        .copied()
        .collect()
}

/// The files `diffusers` does not download for this pipeline: those without a
/// standard weight name.
///
/// A component folder with no standard weight name is kept whole.
fn not_downloaded<'a>(files: &[Entry<'a>], pipeline: &Pipeline) -> Exclusions<'a> {
    let with_weights = folders_with_weights(files);
    files
        .iter()
        .filter(|f| {
            let top = f.dir.split('/').next().unwrap_or_default();
            let kept_whole = pipeline.names(top) && !with_weights.contains(top);
            f.weight.is_none() && !kept_whole
        })
        .map(|f| (f.path, LeftOutReason::NotInPipeline))
        .collect()
}

/// The folders that hold a file with a standard weight name.
fn folders_with_weights<'a>(files: &[Entry<'a>]) -> HashSet<&'a str> {
    files
        .iter()
        .filter(|f| f.weight.is_some())
        .map(|f| f.dir)
        .collect()
}

/// Turns the exclusions into a [`Selection`].
fn finish(files: &[Entry<'_>], out: &Exclusions<'_>, variant: Option<&str>) -> Selection {
    let mut selection = Selection::default();
    let mut with_variant = HashSet::new();
    let mut missing = BTreeSet::new();
    // EXPLICIT: one pass fills both lists and the two folder sets; an iterator
    // chain would need four
    for file in files {
        // BORROW: explicit .to_owned() for &str → owned String
        let filename = file.path.to_owned();
        if let Some(reason) = out.get(file.path) {
            selection.left_out.push(LeftOutFile {
                filename,
                size: file.size,
                reason: *reason,
            });
            continue;
        }
        selection.kept.push(filename);
        if let Some(weight) = file.weight.filter(|_| variant.is_some()) {
            let dir = if file.dir.is_empty() { "." } else { file.dir };
            if weight.variant == variant {
                with_variant.insert(dir);
            } else {
                missing.insert(dir);
            }
        }
    }
    // A folder can hold both when the user asked for the plain file by name.
    missing.retain(|dir| !with_variant.contains(dir));
    selection.kept.sort();
    selection
        .left_out
        .sort_by(|a, b| a.filename.cmp(&b.filename));
    // BORROW: explicit .to_owned() for &str → owned String
    selection.variant_missing = missing.into_iter().map(ToOwned::to_owned).collect();
    selection
}

/// Refuses a variant that no weight file has, naming those that exist.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `variant` is not among them.
fn check_variant(files: &[Entry<'_>], variant: Option<&str>) -> Result<(), FetchError> {
    let Some(wanted) = variant else {
        return Ok(());
    };
    let present: BTreeSet<&str> = files
        .iter()
        .filter_map(|f| f.weight.and_then(|w| w.variant))
        .collect();
    if present.contains(wanted) {
        return Ok(());
    }
    let present: Vec<&str> = present.into_iter().collect();
    let context = if present.is_empty() {
        // BORROW: explicit .to_owned() for &str → owned String
        "the repository has none".to_owned()
    } else {
        format!("the repository has {}", present.join(", "))
    };
    Err(FetchError::InvalidArgument(format!(
        "variant \"{wanted}\" not found ({context})"
    )))
}

/// The full paths the shard indexes in `facts` name, among `files`.
fn shards_named<'a>(files: &[Entry<'a>], facts: &Facts<'_>) -> HashSet<&'a str> {
    let paths: HashSet<String> = facts
        .index_shards
        .iter()
        .flat_map(|(index, shards)| {
            let dir = split_path(index).0;
            shards.iter().map(move |shard| join_path(dir, shard))
        })
        .collect();
    files
        .iter()
        .map(|f| f.path)
        .filter(|path| paths.contains(*path))
        .collect()
}

/// In each folder, the files that hold the same weights as the ones chosen:
/// without a variant asked for, every other precision beside its plain file;
/// with one, the plain file and the other precisions beside it.
///
/// A variant with no plain file is kept, for nothing else holds its weights,
/// and so is one whose name is not a precision's ([`is_weight_copy`]).
fn other_variants<'a>(
    files: &[Entry<'a>],
    variant: Option<&str>,
    named: &HashSet<&str>,
) -> Exclusions<'a> {
    let mut by_weights: HashMap<(&str, &str), Vec<(&'a str, WeightName<'a>)>> = HashMap::new();
    // EXPLICIT: grouping by folder and stem builds a map of lists
    for file in files {
        if let Some(weight) = file.weight {
            by_weights
                .entry((file.dir, weight.stem))
                .or_default()
                .push((file.path, weight));
        }
    }
    let mut out = Exclusions::new();
    // EXPLICIT: each group first settles which variant it keeps, then adds to
    // one shared map
    for group in by_weights.values() {
        let has = |v: Option<&str>| group.iter().any(|(_, w)| w.variant == v);
        let chosen = if variant.is_some() && has(variant) {
            variant
        } else if has(None) {
            None
        } else {
            continue; // EXPLICIT: only other variants here, and no plain file to prefer
        };
        // Both spellings of one variant: `diffusers` prefers the current one.
        let new_form = group
            .iter()
            .any(|(_, w)| w.variant == chosen && !w.old_form);
        for (path, weight) in group {
            let keep = if weight.variant == chosen {
                !(weight.old_form && new_form)
            } else {
                weight.variant.is_some_and(|v| !is_weight_copy(v))
            };
            if !keep && (chosen.is_some() || !named.contains(path)) {
                out.insert(path, LeftOutReason::Variant);
            }
        }
    }
    out
}

/// The files `diffusers` does not load for this pipeline.
///
/// It loads each component from its own folder, or from the repository root
/// when the component has none there; root single-file checkpoints and
/// folders the pipeline does not name are not read. A component folder with
/// no weight name we know is kept whole; one with both, such as the
/// `text_encoder/` of `Lightricks/LTX-2`, is read by the name the component's
/// library uses.
fn outside_pipeline<'a>(
    listing: &[(String, Option<u64>)],
    files: &[Entry<'a>],
    pipeline: &Pipeline,
) -> Exclusions<'a> {
    let folders: HashSet<&str> = listing
        .iter()
        .filter_map(|(path, _)| path.split_once('/').map(|(top, _)| top))
        .collect();
    let root_is_read = pipeline
        .components
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .any(|c| c.has_weights && !folders.contains(c.name.as_str()));
    let with_weights = folders_with_weights(files);
    // The weight name to read in each folder that has it.
    let stems: HashMap<&str, &str> = pipeline
        .components
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .filter_map(|c| Some((c.name.as_str(), c.stem?)))
        .filter(|(dir, stem)| {
            files
                .iter()
                .any(|f| f.dir == *dir && f.weight.is_some_and(|w| w.stem == *stem))
        })
        .collect();
    files
        .iter()
        .filter(|f| {
            let top = f.dir.split('/').next().unwrap_or_default();
            let read = if f.dir.is_empty() {
                root_is_read && f.weight.is_some()
            } else if !pipeline.names(top) {
                false
            } else if with_weights.contains(top) {
                f.dir == top
                    && f.weight
                        .is_some_and(|w| stems.get(top).is_none_or(|stem| w.stem == *stem))
            } else {
                true
            };
            !read
        })
        .map(|f| (f.path, LeftOutReason::NotInPipeline))
        .collect()
}

/// The files a shard index does not name.
///
/// Outside a pipeline, a root [`SHARD_INDEX_FILENAME`] speaks for the whole
/// repository, as `transformers` reads it; any other index speaks for its own
/// folder. An index none of whose shards is listed says nothing: a cache may
/// hold only some other file.
fn not_in_index<'a>(
    files: &[Entry<'a>],
    facts: &Facts<'_>,
    named: &HashSet<&str>,
) -> Exclusions<'a> {
    let whole_repo = facts.pipeline.is_none()
        && facts.index_shards.contains_key(SHARD_INDEX_FILENAME)
        && files
            .iter()
            .any(|f| f.dir.is_empty() && named.contains(f.path));
    let dirs: HashSet<&str> = facts
        .index_shards
        .keys()
        .map(|index| split_path(index).0)
        .filter(|dir| {
            files
                .iter()
                .any(|f| f.dir == *dir && named.contains(f.path))
        })
        .collect();
    files
        .iter()
        .filter(|f| whole_repo || dirs.contains(f.dir))
        .filter(|f| !named.contains(f.path))
        // The variant asked for has an index of its own, which is not read.
        .filter(|f| {
            !(dirs.contains(f.dir)
                && facts.variant.is_some()
                && f.weight.is_some_and(|w| w.variant == facts.variant))
        })
        .map(|f| (f.path, LeftOutReason::NotInIndex))
        .collect()
}

/// Second copies of the root weights in another layout: Mistral's root
/// `consolidated*.safetensors` and `OpenAI`'s `original/` folder.
///
/// The name alone proves nothing, and neither does the size, so both must
/// match: the copy's total is within 1% of the root weights'.
fn second_copies<'a>(files: &[Entry<'a>]) -> Exclusions<'a> {
    let total = |group: &[Entry<'_>]| group.iter().map(|f| f.size).sum::<Option<u64>>();
    // TRAIT_OBJECT: each group below has its own closure type
    let pick = |wanted: &dyn Fn(&Entry<'_>) -> bool| -> Vec<Entry<'a>> {
        files.iter().filter(|f| wanted(f)).copied().collect()
    };
    let root = pick(&|f| f.dir.is_empty() && f.weight.is_some_and(|w| w.variant.is_none()));
    let Some(root_total) = total(&root).filter(|t| *t > 0) else {
        return Exclusions::new();
    };
    let consolidated = pick(&|f| f.dir.is_empty() && f.path.starts_with("consolidated"));
    let original = pick(&|f| f.path.starts_with("original/"));
    [consolidated, original]
        .into_iter()
        .filter(|group| {
            total(group).is_some_and(|t| t > 0 && t.abs_diff(root_total) <= root_total / 100)
        })
        .flatten()
        .map(|f| (f.path, LeftOutReason::SecondCopy))
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )]

    use super::*;

    /// A listing of `(path, size)`.
    fn listing(files: &[(&str, u64)]) -> Vec<(String, Option<u64>)> {
        files
            .iter()
            .map(|(path, size)| ((*path).to_owned(), Some(*size)))
            .collect()
    }

    /// A pipeline naming model components, plus a scheduler and a tokenizer.
    fn pipeline(models: &[&str]) -> Pipeline {
        let mut entries: Vec<String> = models
            .iter()
            .map(|m| format!(r#""{m}":["diffusers","SomeModel"]"#))
            .collect();
        entries.push(r#""scheduler":["diffusers","EulerDiscreteScheduler"]"#.to_owned());
        entries.push(r#""tokenizer":["transformers","CLIPTokenizer"]"#.to_owned());
        entries.push(r#""_class_name":"SomePipeline""#.to_owned());
        Pipeline::parse(&format!("{{{}}}", entries.join(",")), "org/model")
            .unwrap()
            .unwrap()
    }

    /// Selects with no index file read.
    fn select_plain(files: &[(&str, u64)], variant: Option<&str>) -> Selection {
        let facts = Facts {
            variant,
            ..Facts::default()
        };
        select(&listing(files), &facts).unwrap()
    }

    /// The left-out paths with their reasons.
    fn left_out(s: &Selection) -> Vec<(&str, LeftOutReason)> {
        s.left_out
            .iter()
            .map(|f| (f.filename.as_str(), f.reason))
            .collect()
    }

    /// Facts holding one index.
    fn index_facts(index: &str, shards: &[&str]) -> Facts<'static> {
        Facts {
            index_shards: HashMap::from([(
                index.to_owned(),
                shards.iter().map(|s| (*s).to_owned()).collect(),
            )]),
            ..Facts::default()
        }
    }

    /// `stabilityai/stable-diffusion-xl-base-1.0`, sizes in KiB.
    const SDXL: [(&str, u64); 17] = [
        ("model_index.json", 1),
        ("scheduler/scheduler_config.json", 1),
        ("tokenizer/tokenizer_config.json", 1),
        ("unet/config.json", 1),
        ("sd_xl_base_1.0.safetensors", 6_775_430),
        ("sd_xl_base_1.0_0.9vae.safetensors", 6_775_430),
        ("sd_xl_offset_example-lora_1.0.safetensors", 48_396),
        ("text_encoder/model.fp16.safetensors", 240_373),
        ("text_encoder/model.safetensors", 480_725),
        ("text_encoder_2/model.fp16.safetensors", 1_356_769),
        ("text_encoder_2/model.safetensors", 2_713_551),
        ("unet/diffusion_pytorch_model.fp16.safetensors", 5_014_798),
        ("unet/diffusion_pytorch_model.safetensors", 10_029_331),
        ("vae/diffusion_pytorch_model.fp16.safetensors", 163_413),
        ("vae/diffusion_pytorch_model.safetensors", 326_798),
        ("vae_1_0/diffusion_pytorch_model.fp16.safetensors", 163_413),
        ("vae_1_0/diffusion_pytorch_model.safetensors", 326_798),
    ];

    #[test]
    fn weight_names_are_told_from_other_files() {
        let parsed = |name| parse_weight_name(name).map(|w| (w.stem, w.variant, w.old_form));
        assert_eq!(parsed("model.safetensors"), Some(("model", None, false)));
        assert_eq!(
            parsed("diffusion_pytorch_model-00001-of-00003.safetensors"),
            Some(("diffusion_pytorch_model", None, false))
        );
        assert_eq!(
            parsed("model.fp16.safetensors"),
            Some(("model", Some("fp16"), false))
        );
        assert_eq!(
            parsed("diffusion_pytorch_model.non_ema.safetensors"),
            Some(("diffusion_pytorch_model", Some("non_ema"), false))
        );
        assert_eq!(
            parsed("model.fp32-00001-of-00002.safetensors"),
            Some(("model", Some("fp32"), false))
        );
        assert_eq!(
            parsed("diffusion_pytorch_model-00001-of-00002.fp16.safetensors"),
            Some(("diffusion_pytorch_model", Some("fp16"), true))
        );
        for other in [
            "consolidated.safetensors",
            "adapter_model.safetensors",
            "model_mtp.safetensors",
            "modelv2-00001-of-00004.safetensors",
            "tokenizer_head_v9.bf16.safetensors",
            "ltx-video-2b-v0.9.1.safetensors",
            "model.a.b.safetensors",
            "model..safetensors",
            "model.safetensors.index.json",
        ] {
            assert_eq!(parsed(other), None, "{other}");
        }
    }

    #[test]
    fn qwen_3_5_shard_names_are_plain_weights() {
        // `Qwen/Qwen3.5-4B`: reading `safetensors` as a variant would leave
        // the whole model out.
        let name = "model.safetensors-00001-of-00002.safetensors";
        assert_eq!(parse_weight_name(name).unwrap().variant, None);
        let s = select_plain(
            &[
                (name, 5),
                ("model.safetensors-00002-of-00002.safetensors", 5),
            ],
            None,
        );
        assert_eq!(s.kept.len(), 2);
        assert_eq!(left_out(&s), []);
    }

    /// Selects for a download, with no file asked for by name.
    fn download(
        files: &[(&str, u64)],
        pipe: Option<&Pipeline>,
        variant: Option<&str>,
    ) -> Selection {
        select_for_download(&listing(files), pipe, variant, |_| false).unwrap()
    }

    #[test]
    fn a_pipeline_download_takes_what_diffusers_downloads() {
        let pipe = pipeline(&["text_encoder", "text_encoder_2", "unet", "vae"]);
        let s = download(&SDXL, Some(&pipe), None);
        assert_eq!(
            s.kept,
            [
                "text_encoder/model.safetensors",
                "text_encoder_2/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                // Not in `model_index.json`, but `diffusers` downloads it.
                "vae_1_0/diffusion_pytorch_model.safetensors",
            ]
        );
        let s = download(&SDXL, Some(&pipe), Some("fp16"));
        assert_eq!(s.kept.len(), 5);
        assert!(s.kept.iter().all(|f| f.ends_with(".fp16.safetensors")));
        assert_eq!(s.variant_missing, Vec::<String>::new());
    }

    #[test]
    fn a_component_folder_with_other_names_is_downloaded_whole() {
        let pipe = pipeline(&["transformer", "vae"]);
        let files = [
            ("single.safetensors", 9),
            ("transformer/part_a.safetensors", 4),
            ("transformer/sub/part_b.safetensors", 4),
            ("vae/diffusion_pytorch_model.safetensors", 1),
            ("vae/extra.safetensors", 1),
            ("lora/extra.safetensors", 1),
        ];
        assert_eq!(
            download(&files, Some(&pipe), None).kept,
            [
                "transformer/part_a.safetensors",
                "transformer/sub/part_b.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ]
        );
    }

    #[test]
    fn a_model_index_of_another_project_is_not_a_pipeline() {
        for content in [
            // `meituan-longcat/LongCat-Video`
            r#"{"model_name": "LongCat-Video"}"#,
            // `GensPI/Vidu-S3`
            r#"{"_class_name": "P", "components":
                {"lightvae": {"subfolder": "lightvae", "filename": "decoder.safetensors"}}}"#,
            // `LongCat-Video-Avatar-1.5`: `diffusers` needs a `_class_name`
            r#"{"vae": ["diffusers", "AutoencoderKLWan"]}"#,
            "{}",
        ] {
            assert_eq!(Pipeline::parse(content, "org/model").unwrap(), None);
        }
        // A custom pipeline's class is an array.
        let custom = r#"{"_class_name": ["pipeline", "P"], "vae": ["diffusers", "V"]}"#;
        let custom = Pipeline::parse(custom, "org/model").unwrap().unwrap();
        assert_eq!(custom.components.len(), 1);
    }

    #[test]
    fn a_variant_that_is_not_a_precision_is_kept() {
        for copy in [
            "fp16", "FP16", "fp32", "bf16", "int8", "nf4", "8bit", "non_ema", "ema",
        ] {
            assert!(is_weight_copy(copy), "{copy}");
        }
        for part in ["mtp", "visual", "talker", "fp", "bit", "internal", "00001"] {
            assert!(!is_weight_copy(part), "{part}");
        }
        let files = [
            ("model.safetensors", 9),
            ("model.fp16.safetensors", 4),
            ("model.mtp.safetensors", 1),
        ];
        for s in [select_plain(&files, None), download(&files, None, None)] {
            assert_eq!(
                left_out(&s),
                [("model.fp16.safetensors", LeftOutReason::Variant)]
            );
        }
        let s = download(&files, None, Some("fp16"));
        assert_eq!(
            left_out(&s),
            [("model.safetensors", LeftOutReason::Variant)]
        );
        // Asked for by name, it replaces the plain file, as in `diffusers`.
        let s = download(&files, None, Some("mtp"));
        assert_eq!(s.kept, ["model.mtp.safetensors"]);
    }

    #[test]
    fn an_index_decides_for_a_variant_that_is_not_a_precision() {
        let files = [
            ("talker/model-00001-of-00001.safetensors", 9),
            ("talker/model.extra.safetensors", 1),
            ("talker/model.safetensors.index.json", 1),
        ];
        let index = "talker/model.safetensors.index.json";
        assert_eq!(index_files_needed(&listing(&files), None), [index]);
        let both = [
            "model-00001-of-00001.safetensors",
            "model.extra.safetensors",
        ];
        let s = select(&listing(&files), &index_facts(index, &both)).unwrap();
        assert_eq!(left_out(&s), []);
        let s = select(&listing(&files), &index_facts(index, &both[..1])).unwrap();
        assert_eq!(
            left_out(&s),
            [("talker/model.extra.safetensors", LeftOutReason::NotInIndex)]
        );
    }

    #[test]
    fn a_component_with_both_weight_names_is_read_once() {
        // `Lightricks/LTX-2`: its text encoder is a `transformers` model.
        let files = [
            ("text_encoder/diffusion_pytorch_model.safetensors", 5),
            ("text_encoder/model.safetensors", 5),
            ("vae/diffusion_pytorch_model.safetensors", 1),
            ("vae/model.safetensors", 1),
            ("extra/diffusion_pytorch_model.safetensors", 1),
            ("extra/model.safetensors", 1),
        ];
        let content = r#"{"_class_name": "P", "text_encoder": ["transformers", "Gemma3"],
            "vae": ["diffusers", "V"], "extra": ["pipeline_x", "E"]}"#;
        let pipe = Pipeline::parse(content, "org/model").unwrap().unwrap();
        // `diffusers` downloads both names.
        assert_eq!(left_out(&download(&files, Some(&pipe), None)), []);
        let facts = Facts {
            pipeline: Some(pipe),
            ..Facts::default()
        };
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(
            s.kept,
            [
                "extra/diffusion_pytorch_model.safetensors",
                "extra/model.safetensors",
                "text_encoder/model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ]
        );
    }

    #[test]
    fn an_ignored_file_does_not_hide_its_variant() {
        let plain = "unet/diffusion_pytorch_model.safetensors";
        let half = "unet/diffusion_pytorch_model.fp16.safetensors";
        let content = format!(
            r#"{{"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"],
                "_ignore_files": ["{plain}"]}}"#
        );
        let pipe = Pipeline::parse(&content, "org/model").unwrap().unwrap();
        let files = [
            (plain, 2),
            (half, 1),
            ("vae/diffusion_pytorch_model.safetensors", 1),
        ];
        let expected = [(plain, LeftOutReason::NotInPipeline)];
        assert_eq!(left_out(&download(&files, Some(&pipe), None)), expected);
        let facts = Facts {
            pipeline: Some(pipe),
            ..Facts::default()
        };
        assert_eq!(
            left_out(&select(&listing(&files), &facts).unwrap()),
            expected
        );
    }

    #[test]
    fn a_flat_pipeline_keeps_its_root_weights() {
        let pipe = pipeline(&["unet"]);
        let files = [("diffusion_pytorch_model.safetensors", 9)];
        assert_eq!(left_out(&download(&files, Some(&pipe), None)), []);
    }

    #[test]
    fn a_download_keeps_what_an_index_does_not_name() {
        // `moonshotai/Kimi-Audio-7B-Instruct`, and the many `mtp.safetensors`.
        let files = [
            ("model-00001-of-00002.safetensors", 50),
            ("model-00002-of-00002.safetensors", 50),
            ("model.safetensors.index.json", 1),
            ("mtp.safetensors", 3),
            ("whisper-large-v3/model.safetensors", 30),
        ];
        assert_eq!(left_out(&download(&files, None, None)), []);
    }

    #[test]
    fn a_download_leaves_out_second_copies_of_the_same_size() {
        // `openai/gpt-oss-20b`, then Mistral's layout.
        for copy in ["original/model.safetensors", "consolidated.safetensors"] {
            let files = [
                ("model-00000-of-00001.safetensors", 500),
                ("model-00001-of-00001.safetensors", 500),
                (copy, 1_001),
            ];
            let s = download(&files, None, None);
            assert_eq!(left_out(&s), [(copy, LeftOutReason::SecondCopy)]);
            assert!(sizes_needed(files.iter().map(|(path, _)| *path)));
            let other_size = [files[0], files[1], (copy, 1_200)];
            assert_eq!(left_out(&download(&other_size, None, None)), []);
        }
        assert!(!sizes_needed(
            ["model.safetensors", "original/params.json"].into_iter()
        ));
    }

    #[test]
    fn a_file_asked_for_by_name_is_always_downloaded() {
        let pipe = pipeline(&["text_encoder", "text_encoder_2", "unet", "vae"]);
        let s = select_for_download(&listing(&SDXL), Some(&pipe), None, |path| {
            path == "sd_xl_base_1.0.safetensors"
        })
        .unwrap();
        assert!(s.kept.contains(&"sd_xl_base_1.0.safetensors".to_owned()));
        assert_eq!(s.kept.len(), 6);

        // Asking for the plain file as well does not make the variant missing.
        let files = [("model.safetensors", 2), ("model.fp16.safetensors", 1)];
        let s = select_for_download(&listing(&files), None, Some("fp16"), |_| true).unwrap();
        assert_eq!(s.kept.len(), 2);
        assert_eq!(s.variant_missing, Vec::<String>::new());
    }

    #[test]
    fn a_download_of_an_absent_variant_is_an_error() {
        let files = [("model.safetensors", 2)];
        let e = select_for_download(&listing(&files), None, Some("fp16"), |_| false).unwrap_err();
        assert!(
            e.to_string()
                .contains("variant \"fp16\" not found (the repository has none)"),
            "{e}"
        );
    }

    #[test]
    fn a_complete_shard_set_is_recognised_for_either_stem() {
        assert!(is_complete_shard_set(
            "model",
            &[
                "model-00002-of-00002.safetensors",
                "model-00001-of-00002.safetensors",
            ]
        ));
        assert!(is_complete_shard_set(
            "diffusion_pytorch_model",
            &["diffusion_pytorch_model-00001-of-00001.safetensors"]
        ));
    }

    #[test]
    fn anything_else_is_not_a_complete_shard_set() {
        for names in [
            // gpt-oss numbers its shards from 00000, so 00000 is out of range.
            &[
                "model-00000-of-00002.safetensors",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ][..],
            // One shard missing.
            &[
                "model-00001-of-00003.safetensors",
                "model-00003-of-00003.safetensors",
            ],
            // A shard repeated.
            &[
                "model-00001-of-00002.safetensors",
                "model-00001-of-00002.safetensors",
            ],
            // Two totals.
            &[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00003.safetensors",
            ],
            // A file in a subfolder, or with another name.
            &[
                "model-00001-of-00001.safetensors",
                "original/model.safetensors",
            ],
            &["consolidated.safetensors"],
            &[],
        ] {
            assert!(!is_complete_shard_set("model", names), "{names:?}");
        }
    }

    #[test]
    fn an_index_is_needed_only_when_the_names_leave_a_question() {
        let needed = |files: &[&str], pipe: Option<&Pipeline>| {
            let sized: Vec<(&str, u64)> = files.iter().map(|f| (*f, 1)).collect();
            index_files_needed(&listing(&sized), pipe)
        };
        let shards = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
        ];
        assert_eq!(needed(&shards, None), Vec::<String>::new(), "complete set");
        assert_eq!(
            needed(&["a.safetensors", "original/b.safetensors"], None),
            Vec::<String>::new(),
            "no index"
        );
        assert_eq!(
            needed(&["model.safetensors.index.json"], None),
            Vec::<String>::new(),
            "no weights"
        );
        assert_eq!(
            needed(
                &[
                    "model-00001-of-00001.safetensors",
                    "consolidated.safetensors",
                    "model.safetensors.index.json",
                    "sub/extra.safetensors",
                    "sub/model.safetensors.index.json",
                ],
                None
            ),
            ["model.safetensors.index.json"],
            "the root index speaks for the whole repo"
        );
        // SD 3.5's text_encoder_3: fp16 shards beside a complete plain set.
        assert_eq!(
            needed(
                &[
                    "te/model-00001-of-00001.safetensors",
                    "te/model.fp16-00001-of-00001.safetensors",
                    "te/model.safetensors.index.json",
                    "te/model.safetensors.index.fp16.json",
                ],
                None
            ),
            Vec::<String>::new()
        );
        let pipe = pipeline(&["transformer"]);
        assert_eq!(
            needed(
                &[
                    "other/model.safetensors",
                    "other/model.safetensors.index.json",
                    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                    "transformer/diffusion_pytorch_model.safetensors.index.json",
                    "transformer/extra.safetensors",
                ],
                Some(&pipe)
            ),
            ["transformer/diffusion_pytorch_model.safetensors.index.json"],
            "a folder the pipeline does not name is not asked about"
        );
    }

    #[test]
    fn the_root_index_keeps_only_the_named_shards() {
        let files = listing(&[
            ("original/model.safetensors", 30),
            ("model-00001-of-00002.safetensors", 10),
            ("model-00000-of-00002.safetensors", 20),
        ]);
        let facts = index_facts(
            SHARD_INDEX_FILENAME,
            &[
                "model-00000-of-00002.safetensors",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        );
        let s = select(&files, &facts).unwrap();
        assert_eq!(
            s.kept,
            [
                "model-00000-of-00002.safetensors",
                "model-00001-of-00002.safetensors"
            ],
            "the named shards present, in filename order"
        );
        assert_eq!(
            s.left_out,
            [LeftOutFile {
                filename: "original/model.safetensors".to_owned(),
                size: Some(30),
                reason: LeftOutReason::NotInIndex,
            }]
        );
    }

    #[test]
    fn an_index_without_a_listed_shard_says_nothing() {
        let files = [("b.safetensors", 1), ("original/a.safetensors", 1)];
        let facts = index_facts(SHARD_INDEX_FILENAME, &["model-00001-of-00001.safetensors"]);
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(s.kept, ["b.safetensors", "original/a.safetensors"]);
        assert_eq!(left_out(&s), []);
    }

    #[test]
    fn a_subfolder_index_speaks_for_its_folder_only() {
        let files = [
            ("a/model-00001-of-00001.safetensors", 1),
            ("a/old.safetensors", 1),
            ("b/other.safetensors", 1),
        ];
        let facts = index_facts(
            "a/model.safetensors.index.json",
            &["model-00001-of-00001.safetensors"],
        );
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(
            left_out(&s),
            [("a/old.safetensors", LeftOutReason::NotInIndex)]
        );
    }

    #[test]
    fn ordinary_repos_are_read_whole() {
        for files in [
            &[("model.safetensors", 5)][..],
            &[
                ("model-00001-of-00002.safetensors", 5),
                ("model-00002-of-00002.safetensors", 5),
            ],
            // sentence-transformers: `2_Dense/` is part of the model.
            &[("model.safetensors", 500), ("2_Dense/model.safetensors", 2)],
            // A collection of unrelated checkpoints.
            &[
                ("ltx-video-2b-v0.9.safetensors", 9),
                ("ltx-video-2b-v0.9.1.safetensors", 5),
            ],
            &[
                ("adapter_model.safetensors", 1),
                ("extra.bf16.safetensors", 1),
            ],
        ] {
            let s = select_plain(files, None);
            assert_eq!(s.kept.len(), files.len(), "{files:?}");
            assert_eq!(left_out(&s), []);
        }
    }

    #[test]
    fn a_variant_beside_its_plain_file_is_left_out() {
        // `openai/whisper-large-v3`: fp32 shards beside a single plain file.
        let whisper = [
            ("model.fp32-00001-of-00002.safetensors", 4_762),
            ("model.fp32-00002-of-00002.safetensors", 1_126),
            ("model.safetensors", 2_944),
            ("model.safetensors.index.fp32.json", 1),
        ];
        let s = select_plain(&whisper, None);
        assert_eq!(s.kept, ["model.safetensors"]);
        assert!(
            s.left_out
                .iter()
                .all(|f| f.reason == LeftOutReason::Variant)
        );
        let s = select_plain(&whisper, Some("fp32"));
        assert_eq!(
            s.kept,
            [
                "model.fp32-00001-of-00002.safetensors",
                "model.fp32-00002-of-00002.safetensors"
            ]
        );
        assert_eq!(
            left_out(&s),
            [("model.safetensors", LeftOutReason::Variant)]
        );
        assert_eq!(s.variant_missing, Vec::<String>::new());
    }

    #[test]
    fn a_variant_alone_is_kept() {
        let s = select_plain(&[("model.fp16.safetensors", 1)], None);
        assert_eq!(s.kept, ["model.fp16.safetensors"]);
    }

    #[test]
    fn the_current_spelling_of_a_variant_wins_over_the_old_one() {
        let files = [
            ("t/model-00001-of-00001.fp16.safetensors", 1),
            ("t/model.fp16-00001-of-00001.safetensors", 1),
            ("t/model.safetensors", 2),
        ];
        let s = select_plain(&files, Some("fp16"));
        assert_eq!(s.kept, ["t/model.fp16-00001-of-00001.safetensors"]);
        // With the old spelling alone, it is the variant (`fal/AuraFlow`).
        let s = select_plain(&[files[0], files[2]], Some("fp16"));
        assert_eq!(s.kept, ["t/model-00001-of-00001.fp16.safetensors"]);
    }

    #[test]
    fn a_variant_missing_from_a_folder_falls_back_and_is_named() {
        // SD 3.5: no fp16 file for the transformer.
        let files = [
            ("text_encoder/model.fp16.safetensors", 1),
            ("text_encoder/model.safetensors", 2),
            ("transformer/diffusion_pytorch_model.safetensors", 9),
        ];
        let s = select_plain(&files, Some("fp16"));
        assert_eq!(
            s.kept,
            [
                "text_encoder/model.fp16.safetensors",
                "transformer/diffusion_pytorch_model.safetensors"
            ]
        );
        assert_eq!(s.variant_missing, ["transformer"]);
    }

    #[test]
    fn a_variant_no_folder_has_is_an_error_naming_those_present() {
        let facts = Facts {
            variant: Some("fp8"),
            ..Facts::default()
        };
        let err = |files: &[(&str, u64)]| {
            select(&listing(files), &facts)
                .expect_err("refused")
                .to_string()
        };
        assert_eq!(
            err(&[
                ("unet/model.non_ema.safetensors", 1),
                ("unet/model.fp16.safetensors", 1),
            ]),
            "variant \"fp8\" not found (the repository has fp16, non_ema)"
        );
        assert_eq!(
            err(&[("model.safetensors", 1)]),
            "variant \"fp8\" not found (the repository has none)"
        );
    }

    #[test]
    fn a_variant_asked_for_survives_the_root_index() {
        let files = [
            ("model-00001-of-00001.safetensors", 4),
            ("model.fp16-00001-of-00001.safetensors", 2),
            ("consolidated.safetensors", 4),
        ];
        let mut facts = index_facts(SHARD_INDEX_FILENAME, &["model-00001-of-00001.safetensors"]);
        facts.variant = Some("fp16");
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(s.kept, ["model.fp16-00001-of-00001.safetensors"]);
    }

    #[test]
    fn a_pipeline_reads_each_named_component_once() {
        let facts = |variant| Facts {
            pipeline: Some(pipeline(&["text_encoder", "text_encoder_2", "unet", "vae"])),
            variant,
            ..Facts::default()
        };
        let s = select(&listing(&SDXL), &facts(None)).unwrap();
        assert_eq!(
            s.kept,
            [
                "text_encoder/model.safetensors",
                "text_encoder_2/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ]
        );
        let reasons: HashMap<&str, LeftOutReason> = left_out(&s).into_iter().collect();
        assert_eq!(reasons.len(), 9);
        assert_eq!(
            reasons["sd_xl_base_1.0.safetensors"],
            LeftOutReason::NotInPipeline
        );
        assert_eq!(
            reasons["vae_1_0/diffusion_pytorch_model.safetensors"],
            LeftOutReason::NotInPipeline
        );
        assert_eq!(
            reasons["unet/diffusion_pytorch_model.fp16.safetensors"],
            LeftOutReason::Variant
        );

        let s = select(&listing(&SDXL), &facts(Some("fp16"))).unwrap();
        assert_eq!(s.kept.len(), 4);
        assert!(s.kept.iter().all(|f| f.contains(".fp16.")));
        assert_eq!(s.variant_missing, Vec::<String>::new());
    }

    #[test]
    fn a_component_without_a_folder_is_read_from_the_root() {
        // `google/ddpm-cifar10-32`: the unet's weights are at the root.
        let files = [
            ("model_index.json", 1),
            ("diffusion_pytorch_model.safetensors", 5),
            ("extra.safetensors", 5),
        ];
        let facts = Facts {
            pipeline: Some(pipeline(&["unet"])),
            ..Facts::default()
        };
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(s.kept, ["diffusion_pytorch_model.safetensors"]);

        // `stable-audio-open-1.0`: every model has a folder, so the root
        // file is a single-file checkpoint. A scheduler without a folder
        // does not change that.
        let files = [
            ("model.safetensors", 9),
            ("unet/diffusion_pytorch_model.safetensors", 5),
        ];
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(s.kept, ["unet/diffusion_pytorch_model.safetensors"]);
    }

    #[test]
    fn a_component_folder_with_unknown_names_is_kept_whole() {
        let files = [
            ("vae/model.safetensors", 1),
            ("vae/lora.safetensors", 1),
            ("unet/weights.safetensors", 1),
            ("unet/part/b.safetensors", 1),
        ];
        let facts = Facts {
            pipeline: Some(pipeline(&["unet", "vae"])),
            ..Facts::default()
        };
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(
            left_out(&s),
            [("vae/lora.safetensors", LeftOutReason::NotInPipeline)]
        );
    }

    #[test]
    fn a_pipeline_that_names_nothing_present_hides_nothing() {
        let facts = Facts {
            pipeline: Some(pipeline(&["unet"])),
            ..Facts::default()
        };
        let files = [("unet/config.json", 1), ("other/model.safetensors", 1)];
        let s = select(&listing(&files), &facts).unwrap();
        assert_eq!(s.kept, ["other/model.safetensors"]);
    }

    #[test]
    fn a_second_copy_needs_both_its_name_and_its_size() {
        // `mistralai/Voxtral-Mini-4B-Realtime-2602`: no index, two copies.
        let s = select_plain(
            &[
                ("model.safetensors", 1000),
                ("consolidated.safetensors", 1001),
            ],
            None,
        );
        assert_eq!(
            left_out(&s),
            [("consolidated.safetensors", LeftOutReason::SecondCopy)]
        );
        let s = select_plain(
            &[
                ("model.safetensors", 1000),
                ("original/model--00001-of-00002.safetensors", 400),
                ("original/model--00002-of-00002.safetensors", 600),
            ],
            None,
        );
        assert_eq!(s.kept, ["model.safetensors"]);
        // The name with another size, and the size with another name.
        for files in [
            [
                ("model.safetensors", 1000),
                ("consolidated.safetensors", 1011),
            ],
            [
                ("model.safetensors", 1000),
                ("verbose/model.safetensors", 1000),
            ],
        ] {
            assert_eq!(select_plain(&files, None).kept.len(), 2, "{files:?}");
        }
        // An unknown size proves nothing.
        let files = vec![
            ("model.safetensors".to_owned(), None),
            ("consolidated.safetensors".to_owned(), Some(0)),
        ];
        assert_eq!(select(&files, &Facts::default()).unwrap().kept.len(), 2);
    }

    #[test]
    fn a_pipeline_index_is_read_as_diffusers_reads_it() {
        let p = Pipeline::parse(
            r#"{"_class_name":["pipeline","MyPipeline"],"_ignore_files":["a.safetensors"],
                "force_zeros":true,"feature_extractor":[null,null],
                "safety_checker":["stable_diffusion","StableDiffusionSafetyChecker"],
                "scheduler":["diffusers","PNDMScheduler"]}"#,
            "org/model",
        )
        .unwrap()
        .unwrap();
        let got: Vec<(&str, bool)> = p
            .components
            .iter()
            .map(|c| (c.name.as_str(), c.has_weights))
            .collect();
        assert_eq!(
            got,
            [
                ("feature_extractor", false),
                ("safety_checker", true),
                ("scheduler", false)
            ]
        );
        assert_eq!(p.ignore_files, ["a.safetensors"]);
        for bad in ["not json", "[]"] {
            let err = Pipeline::parse(bad, "org/model").unwrap_err();
            assert!(err.to_string().contains("model_index.json"), "{err}");
        }
    }
}
