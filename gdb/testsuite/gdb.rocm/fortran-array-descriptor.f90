! Copyright 2026 Free Software Foundation, Inc.
! Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
!
! This file is part of GDB.
!
! This program is free software; you can redistribute it and/or modify
! it under the terms of the GNU General Public License as published by
! the Free Software Foundation; either version 3 of the License, or
! (at your option) any later version.
!
! This program is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU General Public License for more details.
!
! You should have received a copy of the GNU General Public License
! along with this program.  If not, see <http://www.gnu.org/licenses/>.

module m
  implicit none
contains
  subroutine shp(x)
    real :: x(:)
    !$omp target map(tofrom: x)
    x(1) = 2           ! <-- break here
    !$omp end target
  end subroutine shp
end module m

program main
  use m
  implicit none
  real :: y(4)
  y = 0
  call shp(y)
end program main
