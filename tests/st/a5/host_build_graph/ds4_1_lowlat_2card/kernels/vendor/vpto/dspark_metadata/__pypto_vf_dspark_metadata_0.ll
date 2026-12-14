; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_dspark_metadata_0(ptr addrspace(6) %0, i32 %1, i32 %2, i32 %3) #0 {
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 192
  br label %6

6:                                                ; preds = %aivscope.latch, %4
  %7 = phi i64 [ %38, %aivscope.latch ], [ 0, %4 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %39

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = getelementptr i32, ptr addrspace(6) %5, i64 0
  %12 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %10, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %10, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %3, <256 x i1> %10, i32 1)
  br label %17

17:                                               ; preds = %21, %9
  %18 = phi i16 [ %36, %21 ], [ 0, %9 ]
  %19 = phi ptr addrspace(6) [ %35, %21 ], [ %11, %9 ]
  %20 = icmp slt i16 %18, 3
  br i1 %20, label %21, label %37

21:                                               ; preds = %17
  %22 = sext i16 %18 to i64
  %23 = mul i64 %22, 64
  %24 = trunc i64 %23 to i32
  %25 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %12, i32 %24, <256 x i1> %10)
  %26 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %25, i32 %2, <256 x i1> %10)
  %27 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32> %25, <64 x i32> %16, <256 x i1> %10)
  %28 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %26, i16 7, <256 x i1> %10)
  %29 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %26, <64 x i32> %13, <256 x i1> %10)
  %30 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %28, <64 x i32> %14, <256 x i1> %10)
  %31 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %0, <64 x i32> %30, <256 x i1> %27)
  %32 = call <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32> %31, i32 128, <256 x i1> %10)
  %33 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %32, <64 x i32> %29, <256 x i1> %10)
  %34 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %33, <64 x i32> %15, <256 x i1> %27)
  %35 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %34, ptr addrspace(6) %19, i32 256, i32 2, i32 1, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %36 = add i16 %18, 1
  br label %17

37:                                               ; preds = %17
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %37
  %38 = add i64 %7, 1
  br label %6, !llvm.loop !1

39:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
