//! Worktrees that begin with what is in another one.

use super::super::change::{BeganWith, Brought};
use super::*;

/// `one` changed the first line and added a file. `two` began from that and
/// changed the last line.
struct Two {
    shop: Repository,
    one: Worktree,
    two: Worktree,
}

impl Repository {
    async fn begin_from(&self, from: &Worktree, made_for: &str, only_reads: bool) -> Worktree {
        let make = MakeWorktreeFrom {
            made_for: made_for.to_string(),
            from: from.id.clone(),
            only_reads,
        };
        let begun = self.steps().await.begin_from(make, 2).await;
        begun.expect("a worktree is made")
    }

    async fn throw_away(&self, tree: &Worktree) {
        let running = Running::over(self.config()).await;
        let change = running.look(tree).await.expect("it can be looked at");
        let thrown = running.throw_away(tree, Some(&change.id)).await;
        thrown.expect("it is gone");
    }

    async fn files(&self, tree: &Worktree) -> Vec<String> {
        let told = self.told(tree).await;
        let files = told
            .files
            .iter()
            .map(|file| file.path.display().to_string());
        files.collect()
    }
}

fn with(text: &str, from: &str, to: &str) -> String {
    text.replace(&format!("{from}\n"), &format!("{to}\n"))
}

fn first_first() -> String {
    with(&lines(1..=20), "line 1", "the first")
}

fn last_last(text: &str) -> String {
    with(text, "line 20", "the last")
}

impl Two {
    async fn new() -> Self {
        let shop = Repository::new();
        // The person has an edit of their own, which both begin with.
        shop.write("short.txt", "mine\n");
        let one = shop.begin().await;
        write(&one.folder, "long.txt", &first_first());
        write(&one.folder, "new.txt", "by one\n");
        let two = shop.begin_from(&one, "the second", false).await;
        let here = std::fs::read_to_string(two.folder.join("long.txt"));
        assert_eq!(here.expect("it is there"), first_first());
        assert!(two.folder.join("new.txt").exists());
        write(&two.folder, "long.txt", &last_last(&first_first()));
        Self { shop, one, two }
    }

    async fn is_held_back(&self) {
        let made_for = "a task".to_string();
        let why = NotMerged::ComesAfter { made_for };
        assert_eq!(self.shop.fits(&self.two).await, Err(why.clone()));
        for how in [as_commit(), MergeAs::Edits] {
            assert_eq!(self.shop.merge(&self.two, how).await, Err(why.clone()));
        }
    }
}

#[tokio::test]
async fn its_change_is_its_own_and_is_merged_after_the_one_it_began_from() {
    let Two { shop, one, two } = Two::new().await;
    let held = Two { shop, one, two };
    held.is_held_back().await;
    let Two { shop, one, two } = held;
    let told = shop.told(&two).await;
    assert_eq!(shop.files(&two).await, ["long.txt"]);
    let after = told.after.expect("it is known");
    assert_eq!((&after.worktree, after.has_changed), (&one.id, false));
    assert_eq!(told.brings, []);

    // The first goes on, and the second has what it began with.
    write(&one.folder, "new.txt", "by one, again\n");
    let after = shop.told(&two).await.after.expect("it is known");
    assert!(after.has_changed);

    shop.merge(&one, as_commit()).await.expect("merged");
    let told = shop.told(&two).await;
    assert_eq!((told.after, told.brings), (None, Vec::new()));
    assert_eq!(shop.files(&two).await, ["long.txt"]);
    shop.merge(&two, as_commit()).await.expect("merged");
    assert_eq!(shop.read("long.txt"), last_last(&first_first()));
    assert_eq!(shop.read("new.txt"), "by one, again\n");
    assert_eq!(shop.status(), " M short.txt");
    assert_eq!(shop.git(&["rev-list", "--count", "HEAD"]), "3");
}

#[tokio::test]
async fn after_edits_it_comes_as_edits_or_waits_for_the_persons_commit() {
    let Two { shop, one, two } = Two::new().await;
    shop.merge(&one, MergeAs::Edits).await.expect("merged");
    let told = shop.told(&two).await;
    let waits = NotMerged::NeedsEditsCommitted(paths(&["long.txt", "new.txt"]));
    assert_eq!(told.fits, Err(waits.clone()));
    assert_eq!(told.goes_to(&MergeAs::Edits), Some("main"));
    assert_eq!(shop.merge(&two, as_commit()).await, Err(waits));

    // They word it a little differently, and commit it.
    shop.write("new.txt", "by one, and me\n");
    shop.commit("the first");
    shop.merge(&two, as_commit()).await.expect("merged");
    assert_eq!(shop.read("long.txt"), last_last(&first_first()));
    assert_eq!(shop.read("new.txt"), "by one, and me\n");

    let Two { shop, one, two } = Two::new().await;
    shop.merge(&one, MergeAs::Edits).await.expect("merged");
    shop.merge(&two, MergeAs::Edits).await.expect("merged");
    assert_eq!(shop.read("long.txt"), last_last(&first_first()));
    assert_eq!(shop.git(&["rev-list", "--count", "HEAD"]), "1");
}

#[tokio::test]
async fn when_the_first_is_thrown_away_the_second_has_the_work_of_both_and_says_so() {
    let Two { shop, one, two } = Two::new().await;
    let steps = shop.steps().await;
    let seen = steps.look(&two.id).await.expect("looked at").id;
    shop.throw_away(&one).await;
    // Git tidies up, and everything is still there.
    shop.git(&["gc", "--quiet", "--prune=now"]);

    let told = shop.told(&two).await;
    assert_ne!(told.id, seen, "the person looks once more");
    let brought = Brought {
        made_for: "a task".to_string(),
        kept_as: None,
    };
    assert_eq!((told.after, told.brings), (None, vec![brought]));
    assert_eq!(shop.files(&two).await, ["long.txt", "new.txt"]);
    shop.merge(&two, as_commit()).await.expect("merged");
    assert_eq!(shop.read("long.txt"), last_last(&first_first()));
    assert_eq!(shop.read("new.txt"), "by one\n");
    assert_eq!(shop.status(), " M short.txt");
}

#[tokio::test]
async fn when_the_first_is_kept_as_a_branch_the_second_names_it() {
    let Two { shop, one, two } = Two::new().await;
    let steps = shop.steps().await;
    let mut looked = steps.look(&one.id).await.expect("looked at");
    let kept = steps.keep(&mut looked, "later", "The first").await;
    kept.expect("it is a branch");
    let told = shop.told(&two).await;
    assert_eq!(told.brings[0].kept_as.as_deref(), Some("later"));
    assert_eq!(shop.files(&two).await, ["long.txt", "new.txt"]);
    told.fits.expect("it fits");
}

#[tokio::test]
async fn a_third_follows_the_second_one_step_at_a_time() {
    let Two { shop, one, two } = Two::new().await;
    let three = shop.begin_from(&two, "the third", false).await;
    write(&three.folder, "third.txt", "by three\n");
    let waits_for = |told: Change| told.after.map(|after| after.worktree);
    assert_eq!(waits_for(shop.told(&three).await), Some(two.id.clone()));

    // Without the second, it comes after the first, with the second's work.
    shop.throw_away(&two).await;
    let told = shop.told(&three).await;
    assert_eq!(told.brings[0].made_for, "the second");
    assert_eq!(waits_for(told), Some(one.id.clone()));
    assert_eq!(shop.files(&three).await, ["long.txt", "third.txt"]);

    shop.throw_away(&one).await;
    let told = shop.told(&three).await;
    assert_eq!(told.brings.len(), 2);
    assert_eq!(waits_for(told), None);
    let all = ["long.txt", "new.txt", "third.txt"];
    assert_eq!(shop.files(&three).await, all);
    shop.merge(&three, as_commit()).await.expect("merged");
    assert_eq!(shop.read("long.txt"), last_last(&first_first()));
}

#[tokio::test]
async fn one_that_only_reads_never_has_a_change() {
    let Two { shop, one, .. } = Two::new().await;
    let reads = shop.begin_from(&one, "a reader", true).await;
    shop.throw_away(&one).await;
    let told = shop.told(&reads).await;
    assert_eq!((told.files, told.brings), (Vec::new(), Vec::new()));
    assert!(reads.folder.join("new.txt").exists());
}

#[tokio::test]
async fn it_keeps_what_it_has_while_it_rests_and_is_listed_like_any_other() {
    let Two { shop, one, two } = Two::new().await;
    let steps = shop.steps().await;
    assert!(steps.fold(&two.id).await.expect("its files go"));
    shop.throw_away(&one).await;
    shop.git(&["gc", "--quiet", "--prune=now"]);
    let two = steps.take_up(&two.id).await.expect("its files come");
    let long = std::fs::read_to_string(two.folder.join("long.txt"));
    assert_eq!(long.expect("there"), last_last(&first_first()));
    assert_eq!(shop.files(&two).await, ["long.txt", "new.txt"]);
    let running = Running::over(shop.config()).await;
    assert_eq!(running.list().await.len(), 1);
}

#[tokio::test]
async fn a_merge_that_was_cut_off_is_handed_on_at_the_next_start() {
    let Two { shop, one, two } = Two::new().await;
    for (at, is_merged) in [(Cut::IndexMade, false), (Cut::BranchMoved, true)] {
        let mut steps = shop.steps().await;
        let mut looked = steps.look(&one.id).await.expect("looked at");
        steps.cut = Some(at);
        let cut = steps.merge(&mut looked, "main", as_commit()).await;
        cut.expect_err("it is cut off");
        let _ = std::fs::remove_file(shop.top().join(".git/index.lock"));
        let steps = shop.steps().await;
        steps.settle(&one.id).await.expect("it is settled");
        assert_eq!(shop.told(&two).await.after.is_none(), is_merged);
    }
    shop.merge(&two, as_commit()).await.expect("merged");
}

#[tokio::test]
async fn what_became_of_a_first_that_is_gone_without_a_word_is_found_out() {
    // A program that knows nothing of the second can merge the first.
    for how in [None, Some(as_commit()), Some(MergeAs::Edits)] {
        let Two { shop, one, two } = Two::new().await;
        let began = shop.all();
        let began = std::fs::read_dir(began).expect("listed").flatten();
        let began = began.map(|entry| entry.path().join(two.id.to_string()).join("began.json"));
        let began = began.into_iter().find(|path| path.exists());
        let began = began.expect("it is written down");
        let was = std::fs::read(&began).expect("read");
        match how.clone() {
            None => shop.throw_away(&one).await,
            Some(how) => drop(shop.merge(&one, how).await.expect("merged")),
        }
        if how.is_some() {
            std::fs::write(&began, was).expect("written");
        }
        let told = shop.told(&two).await;
        assert_eq!(told.after, None);
        match how {
            None => assert_eq!(told.brings.len(), 1),
            Some(MergeAs::Edits) => assert_eq!(
                told.fits,
                Err(NotMerged::NeedsEditsCommitted(paths(&[
                    "long.txt", "new.txt"
                ])))
            ),
            Some(_) => {
                told.fits.expect("it fits");
                assert_eq!(told.brings, []);
            }
        }
    }
}

#[tokio::test]
async fn what_it_began_with_can_be_read_when_the_first_is_gone() {
    let Two { shop, one, two } = Two::new().await;
    shop.throw_away(&one).await;
    let steps = shop.steps().await;
    let all = steps.start_of(&two.id, None).await.expect("it is read");
    let files: Vec<_> = all.files.iter().map(|file| file.path.as_path()).collect();
    assert_eq!(files, [Path::new("long.txt"), Path::new("new.txt")]);
    for part in ["+the first", "+by one"] {
        assert!(all.diff.text.contains(part), "{part}: {}", all.diff.text);
    }
    // Neither its own change nor what the person had is in it.
    for part in ["the last", "mine"] {
        assert!(!all.diff.text.contains(part), "{part}: {}", all.diff.text);
    }
    let new = steps.start_of(&two.id, Some(Path::new("new.txt"))).await;
    let new = new.expect("it is read");
    assert_eq!(new.files.len(), 1);
    assert!(new.diff.text.contains("+by one") && !new.diff.text.contains("the first"));
    let none = steps.start_of(&two.id, Some(Path::new("short.txt"))).await;
    assert_eq!(none, Ok(BeganWith::default()));
    let own = shop.begin().await;
    assert_eq!(
        steps.start_of(&own.id, None).await,
        Ok(BeganWith::default())
    );
}
