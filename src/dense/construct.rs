use super::Matrix;
use super::layout::Layout;
use super::order::Order;
use crate::error::Result;
use crate::index::Index;
use crate::shape::AsShape;
use alloc::vec;
use alloc::vec::Vec;

impl<T, O> Matrix<T, O>
where
    O: Order,
{
    /// Constructs a new, empty [`Matrix<T, O>`].
    ///
    /// # Examples
    ///
    /// ```
    /// use matreex::Matrix;
    ///
    /// let matrix = Matrix::<i32>::new();
    /// assert_eq!(matrix.nrows(), 0);
    /// assert_eq!(matrix.ncols(), 0);
    /// assert!(matrix.is_empty());
    /// ```
    pub const fn new() -> Self {
        let layout = Layout::DEFAULT;
        let data = Vec::new();
        Self { layout, data }
    }

    /// Constructs a new, empty [`Matrix<T, O>`] with at least the specified capacity.
    ///
    /// # Errors
    ///
    /// - [`Error::CapacityOverflow`] if the required capacity in bytes exceeds [`isize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use matreex::Matrix;
    ///
    /// let matrix = Matrix::<i32>::with_capacity(10)?;
    /// assert_eq!(matrix.nrows(), 0);
    /// assert_eq!(matrix.ncols(), 0);
    /// assert!(matrix.is_empty());
    /// assert!(matrix.capacity() >= 10);
    /// #
    /// # Ok::<(), matreex::Error>(())
    /// ```
    ///
    /// [`Error::CapacityOverflow`]: crate::error::Error::CapacityOverflow
    pub fn with_capacity(capacity: usize) -> Result<Self> {
        Layout::<T, O>::check_size(capacity)?;
        let layout = Layout::default();
        let data = Vec::with_capacity(capacity);
        Ok(Self { layout, data })
    }

    /// Constructs a new [`Matrix<T, O>`] with the specified shape, filled with
    /// values generated based on their corresponding indices.
    ///
    /// # Errors
    ///
    /// - [`Error::SizeOverflow`] if the size of the shape exceeds [`usize::MAX`].
    /// - [`Error::CapacityOverflow`] if the required capacity in bytes exceeds [`isize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use matreex::{Index, Matrix, matrix};
    ///
    /// let matrix = Matrix::from_fn((2, 3), |index| index)?;
    /// assert_eq!(
    ///     matrix,
    ///     matrix![
    ///         [Index::new(0, 0), Index::new(0, 1), Index::new(0, 2)],
    ///         [Index::new(1, 0), Index::new(1, 1), Index::new(1, 2)],
    ///     ]
    /// );
    /// #
    /// # Ok::<(), matreex::Error>(())
    /// ```
    ///
    /// [`Error::SizeOverflow`]: crate::error::Error::SizeOverflow
    /// [`Error::CapacityOverflow`]: crate::error::Error::CapacityOverflow
    pub fn from_fn<S, F>(shape: S, mut f: F) -> Result<Self>
    where
        S: AsShape,
        F: FnMut(Index) -> T,
    {
        let (layout, size) = Layout::from_shape(shape)?;
        let stride = layout.stride();
        let mut data = Vec::with_capacity(size);
        for index in 0..size {
            let index = Index::from_linear::<O>(index, stride);
            let value = f(index);
            data.push(value);
        }
        Ok(Self { layout, data })
    }
}

impl<T, O> Matrix<T, O>
where
    T: Clone,
    O: Order,
{
    /// Constructs a new [`Matrix<T, O>`] with the specified shape, filled with the
    /// given value.
    ///
    /// # Errors
    ///
    /// - [`Error::SizeOverflow`] if the size of the shape exceeds [`usize::MAX`].
    /// - [`Error::CapacityOverflow`] if the required capacity in bytes exceeds [`isize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use matreex::{Matrix, matrix};
    ///
    /// let matrix = Matrix::from_value((2, 3), 0)?;
    /// assert_eq!(matrix, matrix![[0, 0, 0], [0, 0, 0]]);
    /// #
    /// # Ok::<(), matreex::Error>(())
    /// ```
    ///
    /// [`Error::SizeOverflow`]: crate::error::Error::SizeOverflow
    /// [`Error::CapacityOverflow`]: crate::error::Error::CapacityOverflow
    pub fn from_value<S>(shape: S, value: T) -> Result<Self>
    where
        S: AsShape,
    {
        let (layout, size) = Layout::from_shape(shape)?;
        let data = vec![value; size];
        Ok(Self { layout, data })
    }
}

impl<T, O> Matrix<T, O>
where
    T: Default,
    O: Order,
{
    /// Constructs a new [`Matrix<T, O>`] with the specified shape, filled with the
    /// default value.
    ///
    /// # Errors
    ///
    /// - [`Error::SizeOverflow`] if the size of the shape exceeds [`usize::MAX`].
    /// - [`Error::CapacityOverflow`] if the required capacity in bytes exceeds [`isize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use matreex::{Matrix, matrix};
    ///
    /// let matrix = Matrix::<i32>::from_default((2, 3))?;
    /// assert_eq!(matrix, matrix![[0, 0, 0], [0, 0, 0]]);
    /// #
    /// # Ok::<(), matreex::Error>(())
    /// ```
    ///
    /// [`Error::SizeOverflow`]: crate::error::Error::SizeOverflow
    /// [`Error::CapacityOverflow`]: crate::error::Error::CapacityOverflow
    pub fn from_default<S>(shape: S) -> Result<Self>
    where
        S: AsShape,
    {
        let (layout, size) = Layout::from_shape(shape)?;
        let mut data = Vec::with_capacity(size);
        data.resize_with(size, T::default);
        Ok(Self { layout, data })
    }
}

impl<T, O> Default for Matrix<T, O>
where
    O: Order,
{
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::index::Index;
    use crate::shape::Shape;
    use crate::{dispatch_unary, matrix};

    #[test]
    fn test_new() {
        dispatch_unary! {{
            let matrix = Matrix::<i32, O>::new();
            assert_eq!(matrix.nrows(), 0);
            assert_eq!(matrix.ncols(), 0);
            assert!(matrix.is_empty());
        }}
    }

    #[test]
    fn test_with_capacity() -> Result<()> {
        dispatch_unary! {{
            let matrix = Matrix::<i32, O>::with_capacity(10)?;
            assert_eq!(matrix.nrows(), 0);
            assert_eq!(matrix.ncols(), 0);
            assert!(matrix.is_empty());
            assert!(matrix.capacity() >= 10);
        }}

        Ok(())
    }

    #[test]
    fn test_from_fn() -> Result<()> {
        dispatch_unary! {{
            let shape = Shape::new(2, 3);
            let matrix = Matrix::<Index, O>::from_fn(shape, |index| index)?;
            let expected = matrix![
                [Index::new(0, 0), Index::new(0, 1), Index::new(0, 2)],
                [Index::new(1, 0), Index::new(1, 1), Index::new(1, 2)],
            ];
            assert_eq!(matrix, expected);

            // Assert no panic from unraveling indices occurs.
            let shape = Shape::new(2, 0);
            let matrix = Matrix::<Index, O>::from_fn(shape, |index| index)?;
            let expected = matrix![[Index::default(); 0]; 2];
            assert_eq!(matrix, expected);

            // Assert no panic from unraveling indices occurs.
            let shape = Shape::new(0, 3);
            let matrix = Matrix::<Index, O>::from_fn(shape, |index| index)?;
            let expected = matrix![[Index::default(); 3]; 0];
            assert_eq!(matrix, expected);

            let shape = Shape::new(2, usize::MAX);
            let error = Matrix::<i32, O>::from_fn(shape, |_| 0).unwrap_err();
            assert_eq!(error, Error::SizeOverflow);

            let shape = Shape::new(1, usize::MAX);
            let error = Matrix::<i32, O>::from_fn(shape, |_| 0).unwrap_err();
            assert_eq!(error, Error::CapacityOverflow);

            // Unable to cover.
            // let shape = Shape::new(1, usize::MAX);
            // assert!(Matrix::<(), O>::from_fn(shape, |_| ()).is_ok());
        }}

        Ok(())
    }

    #[test]
    fn test_from_value() -> Result<()> {
        dispatch_unary! {{
            let shape = Shape::new(2, 3);
            let matrix = Matrix::<i32, O>::from_value(shape, 0)?;
            let expected = matrix![[0, 0, 0], [0, 0, 0]];
            assert_eq!(matrix, expected);

            let shape = Shape::new(2, usize::MAX);
            let error = Matrix::<i32, O>::from_value(shape, 0).unwrap_err();
            assert_eq!(error, Error::SizeOverflow);

            let shape = Shape::new(1, usize::MAX);
            let error = Matrix::<i32, O>::from_value(shape, 0).unwrap_err();
            assert_eq!(error, Error::CapacityOverflow);

            let shape = Shape::new(1, usize::MAX);
            assert!(Matrix::<(), O>::from_value(shape, ()).is_ok());
        }}

        Ok(())
    }

    #[test]
    fn test_from_default() -> Result<()> {
        dispatch_unary! {{
            let shape = Shape::new(2, 3);
            let matrix = Matrix::<i32, O>::from_default(shape)?;
            let expected = matrix![[0, 0, 0], [0, 0, 0]];
            assert_eq!(matrix, expected);

            let shape = Shape::new(2, usize::MAX);
            let error = Matrix::<i32, O>::from_default(shape).unwrap_err();
            assert_eq!(error, Error::SizeOverflow);

            let shape = Shape::new(1, usize::MAX);
            let error = Matrix::<i32, O>::from_default(shape).unwrap_err();
            assert_eq!(error, Error::CapacityOverflow);

            // Unable to cover.
            // let shape = Shape::new(1, usize::MAX);
            // assert!(Matrix::<(), O>::from_default(shape).is_ok());
        }}

        Ok(())
    }

    #[test]
    fn test_default() {
        dispatch_unary! {{
            let matrix = Matrix::<i32, O>::default();
            assert_eq!(matrix.nrows(), 0);
            assert_eq!(matrix.ncols(), 0);
            assert!(matrix.is_empty());
        }}
    }
}
